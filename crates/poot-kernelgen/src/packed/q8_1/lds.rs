//! Compact raw packed-block LDS staging and descriptor-driven in-register `s8x4` / factor decode
//! for `Q8_1` packed contractions (POOT-1762, FR-014, SC-001).
//!
//! Every `ValueMap::Integer` + `OperandStorage::Blocks` weight block is staged in LDS as
//! `words_per_block = block.bytes.div_ceil(4)` raw `Ty::U32` words starting at byte 0 (using a
//! funnel shift on load when `block.bytes % 4 != 0`), with `w_stride_words = words_per_block | 1`
//! (at most 1 word of bank-conflict padding: 148 B for `Q4_K`, 84 B for `Q2_K`). No intermediate
//! `F16` or unpacked `s8` weight LDS buffer is ever allocated.

use poot_kernel_ir::{BinOp, Constant, Local, Operand, Rvalue, Ty};
use poot_quant::{
    BitLayout, BlockLayout, Field, FieldEncoding, FloatFormat, FormatDescriptor, MinSign,
    OperandRole, OperandStorage, Piece, Segment, ValueMap, WeightFormat,
};
use poot_target::RoundingConversions;

use super::quantize::emit_f16_bits_to_f32;
use crate::KernelGenError;
use crate::emit::{Emit, bin, c32, copy, cu, emit_byte_stride_words};
use crate::helpers::elem;

/// Validated block-format metadata for `Q8_1` integer contractions.
pub(crate) struct Q8_1BlockInfo {
    pub(crate) layout: BlockLayout,
    pub(crate) codes: Field,
    pub(crate) scale: Option<Field>,
    pub(crate) sub_scale: Option<Field>,
    pub(crate) min: Option<Field>,
    pub(crate) sub_min: Option<Field>,
    pub(crate) min_sign: Option<MinSign>,
    /// `K_step = min(factor_run, 32)` (`16` or `32`).
    pub(crate) k_step: usize,
    /// Raw payload words per block (`block.bytes.div_ceil(4)`).
    pub(crate) words_per_block: usize,
    /// LDS stride per column in `u32` words (`words_per_block | 1`, odd for bank-conflict-free LDS).
    pub(crate) w_stride_words: usize,
}

impl Q8_1BlockInfo {
    /// Validate that `format` is `ValueMap::Integer` + `OperandStorage::Blocks` and extract its
    /// descriptor-driven layout parameters.
    pub(crate) fn of(format: WeightFormat) -> Result<Self, KernelGenError> {
        let descriptor = format.descriptor();
        Self::of_descriptor(&descriptor)
    }

    pub(crate) fn of_descriptor(descriptor: &FormatDescriptor) -> Result<Self, KernelGenError> {
        let format = descriptor.format;
        let OperandStorage::Blocks(layout) = descriptor.storage else {
            return Err(KernelGenError::UnsupportedDescriptor {
                format,
                reason: "Q8_1 requires block storage",
            });
        };
        if descriptor.value != ValueMap::Integer {
            return Err(KernelGenError::UnsupportedDescriptor {
                format,
                reason: "Q8_1 requires ValueMap::Integer",
            });
        }
        if layout.values == 0 || !layout.values.is_multiple_of(32) {
            return Err(KernelGenError::UnsupportedDescriptor {
                format,
                reason: "Q8_1 requires block values to be a positive multiple of 32",
            });
        }
        let Some(codes) = layout.field(OperandRole::Codes).map(|f| f.field) else {
            return Err(KernelGenError::UnsupportedDescriptor {
                format,
                reason: "missing Codes field",
            });
        };
        let scale = layout.field(OperandRole::Scale).map(|f| f.field);
        let sub_scale = layout.field(OperandRole::SubScale).map(|f| f.field);
        let min = layout.field(OperandRole::Min).map(|f| f.field);
        let sub_min = layout.field(OperandRole::SubMin).map(|f| f.field);
        let factor_run = [scale, sub_scale, min, sub_min]
            .into_iter()
            .flatten()
            .flat_map(|field| field.pieces.iter())
            .map(|piece| piece.layout.constant_run() as usize)
            .min()
            .unwrap_or(layout.values);
        let k_step = factor_run.min(32);
        if k_step != 16 && k_step != 32 {
            return Err(KernelGenError::UnsupportedDescriptor {
                format,
                reason: "Q8_1 requires K_step = min(factor_run, 32) to be 16 or 32",
            });
        }
        let words_per_block = layout.bytes.div_ceil(4);
        let w_stride_words = words_per_block | 1;
        Ok(Self {
            layout,
            codes,
            scale,
            sub_scale,
            min,
            sub_min,
            min_sign: descriptor.min_sign,
            k_step,
            words_per_block,
            w_stride_words,
        })
    }

    /// Number of 32-element `Q8_1` sub-blocks per weight block (`1` for 32-value, `8` for 256-value).
    pub(crate) const fn q8_subs_per_wblock(&self) -> usize {
        self.layout.values / 32
    }

    /// Bytes of `W_lds` staged for `edge_n` weight columns (one weight block per column).
    pub(crate) const fn weight_lds_bytes(&self, edge_n: usize) -> usize {
        edge_n * self.w_stride_words * 4
    }
}

/// Decoded float factors for one `(col, local_k0)` weight sub-block.
#[derive(Clone, Copy)]
pub(crate) struct SubBlockFactors {
    pub(crate) scale_w: Local,
    pub(crate) signed_min_w: Option<Local>,
}

/// Block-constant float factors decoded once per `wb` for one owned weight column.
///
/// Any `Scale` or `Min` field whose `constant_run()` covers the entire weight block (`>= values`,
/// true for `Q4_K`, `Q5_K`, `Q6_K`, `Q2_K`, `Q3_K`, `TQ2_0`, `Q8_0`, `Q4_0..Q5_1`) is decoded once
/// per `wb` here rather than repeated on every 16- or 32-element sub-block.
#[derive(Clone, Copy)]
pub(crate) struct HoistedColFactors {
    pub(crate) scale: Option<Local>,
    pub(crate) signed_min: Option<Local>,
}

/// Inputs for cooperative raw packed-block staging into `w_lds_array`.
pub(crate) struct RawWeightStage<'a> {
    pub(crate) info: &'a Q8_1BlockInfo,
    pub(crate) w_lds_array: u8,
    pub(crate) words_buf: Local,
    pub(crate) last_word_idx: Local,
    /// Optional `u32`-word offset of the selected expert's slab.
    pub(crate) slab_words: Option<Local>,
    pub(crate) col_base: Local,
    pub(crate) block_weight_row0: Local,
    pub(crate) max_weight_row: Local,
    pub(crate) blocks_per_row: Local,
    pub(crate) wb: Local,
    pub(crate) lane: Local,
    pub(crate) edge_n: usize,
    pub(crate) workgroup_lanes: usize,
}

/// Stage a single raw packed weight word at `slot_u32` (`0..edge_n * words_per_block`) into
/// `w_lds_array`, funnel-shifting on load whenever `block.bytes % 4 != 0`.
fn emit_stage_raw_weight_word(e: &mut Emit, stage: &RawWeightStage<'_>, slot_u32: Local) {
    let info = stage.info;
    let words_per_block = info.words_per_block;
    let w_stride = info.w_stride_words;
    let block_bytes = info.layout.bytes;

    let col_in_tile_u32 = bin(
        e,
        Ty::U32,
        BinOp::Div,
        copy(slot_u32),
        c32(words_per_block as u32),
    );
    let word_in_block_u32 = bin(
        e,
        Ty::U32,
        BinOp::Rem,
        copy(slot_u32),
        c32(words_per_block as u32),
    );
    let col_in_tile = e.let_(
        Ty::Usize,
        Rvalue::Cast {
            to: Ty::Usize,
            operand: copy(col_in_tile_u32),
        },
    );
    let word_in_block = e.let_(
        Ty::Usize,
        Rvalue::Cast {
            to: Ty::Usize,
            operand: copy(word_in_block_u32),
        },
    );
    let col_in_block = bin(
        e,
        Ty::Usize,
        BinOp::Add,
        copy(stage.col_base),
        copy(col_in_tile),
    );
    let raw_w_row = bin(
        e,
        Ty::Usize,
        BinOp::Add,
        copy(stage.block_weight_row0),
        copy(col_in_block),
    );
    let w_row = bin(
        e,
        Ty::Usize,
        BinOp::Min,
        copy(raw_w_row),
        copy(stage.max_weight_row),
    );
    let block_idx = {
        let row_blocks = bin(
            e,
            Ty::Usize,
            BinOp::Mul,
            copy(w_row),
            copy(stage.blocks_per_row),
        );
        bin(e, Ty::Usize, BinOp::Add, copy(row_blocks), copy(stage.wb))
    };
    let (rel_word, byte_rem_opt) = emit_byte_stride_words(e, block_idx, block_bytes);
    let word0 = match stage.slab_words {
        Some(slab) => bin(e, Ty::Usize, BinOp::Add, copy(slab), copy(rel_word)),
        None => rel_word,
    };
    let g_word = bin(e, Ty::Usize, BinOp::Add, copy(word0), copy(word_in_block));
    let lo_idx = bin(
        e,
        Ty::Usize,
        BinOp::Min,
        copy(g_word),
        copy(stage.last_word_idx),
    );
    let lo = e.let_(
        Ty::U32,
        Rvalue::Use(Operand::Copy(elem(stage.words_buf, lo_idx))),
    );
    let word_val = match byte_rem_opt {
        None => lo,
        Some(byte_rem) => {
            let byte_rem_u32 = e.let_(
                Ty::U32,
                Rvalue::Cast {
                    to: Ty::U32,
                    operand: copy(byte_rem),
                },
            );
            let bit_shift = bin(e, Ty::U32, BinOp::Shl, copy(byte_rem_u32), c32(3));
            let g_next = bin(e, Ty::Usize, BinOp::Add, copy(g_word), cu(1));
            let hi_idx = bin(
                e,
                Ty::Usize,
                BinOp::Min,
                copy(g_next),
                copy(stage.last_word_idx),
            );
            let hi = e.let_(
                Ty::U32,
                Rvalue::Use(Operand::Copy(elem(stage.words_buf, hi_idx))),
            );
            let lo_shifted = bin(e, Ty::U32, BinOp::Shr, copy(lo), copy(bit_shift));
            let is_zero = bin(e, Ty::Bool, BinOp::Eq, copy(bit_shift), c32(0));
            let zero_u32 = e.let_(Ty::U32, Rvalue::Use(c32(0)));
            let inv_raw = bin(e, Ty::U32, BinOp::Sub, c32(32), copy(bit_shift));
            let inv_shift = e.let_(
                Ty::U32,
                Rvalue::Select {
                    condition: copy(is_zero),
                    if_true: copy(zero_u32),
                    if_false: copy(inv_raw),
                },
            );
            let hi_shifted = bin(e, Ty::U32, BinOp::Shl, copy(hi), copy(inv_shift));
            let hi_part = e.let_(
                Ty::U32,
                Rvalue::Select {
                    condition: copy(is_zero),
                    if_true: copy(zero_u32),
                    if_false: copy(hi_shifted),
                },
            );
            bin(e, Ty::U32, BinOp::BitOr, copy(lo_shifted), copy(hi_part))
        }
    };

    let lds_idx = {
        let col_off = bin(e, Ty::Usize, BinOp::Mul, copy(col_in_tile), cu(w_stride));
        bin(e, Ty::Usize, BinOp::Add, copy(col_off), copy(word_in_block))
    };
    e.write_lds(stage.w_lds_array, copy(lds_idx), copy(word_val));
}

/// Cooperatively stage `edge_n` raw packed weight blocks for weight-block index `wb` into
/// `w_lds_array` (`edge_n * w_stride_words` `u32` words), using 128-bit `u32x4` `VectorLoad` when
/// `block.bytes % 16 == 0` (e.g. `Q4_K` = 144 B, `Q5_K` = 176 B) and scalar `u32` (funnel-shifted
/// when `block.bytes % 4 != 0`) otherwise so every staged block starts at byte 0 in LDS.
pub(crate) fn emit_stage_raw_weight_blocks(e: &mut Emit, stage: &RawWeightStage<'_>) {
    let info = stage.info;
    let words_per_block = info.words_per_block;
    let w_stride = info.w_stride_words;
    let block_bytes = info.layout.bytes;
    let lane_u32 = e.let_(
        Ty::U32,
        Rvalue::Cast {
            to: Ty::U32,
            operand: copy(stage.lane),
        },
    );

    // 16-byte-aligned dense blocks (`Q4_K`, `Q5_K`): every block in global memory (and every
    // stacked expert slab, since `slab_bytes = rows * blocks_per_row * block_bytes`) starts on a
    // 16-byte boundary, enabling 128-bit `u32x4` global loads without clamping away alignment.
    if block_bytes.is_multiple_of(16) && words_per_block * 4 == block_bytes {
        let vecs_per_block = words_per_block / 4;
        let total_vecs = stage.edge_n * vecs_per_block;
        let vec4_ty = Ty::Vec {
            elem: Box::new(Ty::U32),
            lanes: 4,
        };
        for iter in 0..total_vecs.div_ceil(stage.workgroup_lanes) {
            let slot_u32 = if iter == 0 {
                lane_u32
            } else {
                bin(
                    e,
                    Ty::U32,
                    BinOp::Add,
                    copy(lane_u32),
                    c32((iter * stage.workgroup_lanes) as u32),
                )
            };
            let clamped_u32 = if total_vecs.is_multiple_of(stage.workgroup_lanes) {
                slot_u32
            } else {
                bin(
                    e,
                    Ty::U32,
                    BinOp::Min,
                    copy(slot_u32),
                    c32((total_vecs - 1) as u32),
                )
            };
            let col_in_tile_u32 = bin(
                e,
                Ty::U32,
                BinOp::Div,
                copy(clamped_u32),
                c32(vecs_per_block as u32),
            );
            let vec_in_block_u32 = bin(
                e,
                Ty::U32,
                BinOp::Rem,
                copy(clamped_u32),
                c32(vecs_per_block as u32),
            );
            let word_in_block_u32 = bin(e, Ty::U32, BinOp::Shl, copy(vec_in_block_u32), c32(2));
            let col_in_tile = e.let_(
                Ty::Usize,
                Rvalue::Cast {
                    to: Ty::Usize,
                    operand: copy(col_in_tile_u32),
                },
            );
            let word_in_block = e.let_(
                Ty::Usize,
                Rvalue::Cast {
                    to: Ty::Usize,
                    operand: copy(word_in_block_u32),
                },
            );
            let col_in_block = bin(
                e,
                Ty::Usize,
                BinOp::Add,
                copy(stage.col_base),
                copy(col_in_tile),
            );
            let raw_w_row = bin(
                e,
                Ty::Usize,
                BinOp::Add,
                copy(stage.block_weight_row0),
                copy(col_in_block),
            );
            let w_row = bin(
                e,
                Ty::Usize,
                BinOp::Min,
                copy(raw_w_row),
                copy(stage.max_weight_row),
            );
            let block_idx = {
                let row_blocks = bin(
                    e,
                    Ty::Usize,
                    BinOp::Mul,
                    copy(w_row),
                    copy(stage.blocks_per_row),
                );
                bin(e, Ty::Usize, BinOp::Add, copy(row_blocks), copy(stage.wb))
            };
            let rel_word = bin(
                e,
                Ty::Usize,
                BinOp::Mul,
                copy(block_idx),
                cu(words_per_block),
            );
            let word0 = match stage.slab_words {
                Some(slab) => bin(e, Ty::Usize, BinOp::Add, copy(slab), copy(rel_word)),
                None => rel_word,
            };
            let g_word = bin(e, Ty::Usize, BinOp::Add, copy(word0), copy(word_in_block));
            let vec_val = e.let_(
                vec4_ty.clone(),
                Rvalue::VectorLoad {
                    place: elem(stage.words_buf, g_word),
                    align_bytes: 16,
                },
            );
            let lds_base = {
                let col_off = bin(e, Ty::Usize, BinOp::Mul, copy(col_in_tile), cu(w_stride));
                bin(e, Ty::Usize, BinOp::Add, copy(col_off), copy(word_in_block))
            };
            for j in 0..4u32 {
                let word_j = e.let_(
                    Ty::U32,
                    Rvalue::VectorExtract {
                        vector: copy(vec_val),
                        lane: j,
                    },
                );
                let lds_idx = if j == 0 {
                    lds_base
                } else {
                    bin(e, Ty::Usize, BinOp::Add, copy(lds_base), cu(j as usize))
                };
                e.write_lds(stage.w_lds_array, copy(lds_idx), copy(word_j));
            }
        }
        return;
    }

    let total_words = stage.edge_n * words_per_block;

    for iter in 0..total_words.div_ceil(stage.workgroup_lanes) {
        let slot_u32 = if iter == 0 {
            lane_u32
        } else {
            bin(
                e,
                Ty::U32,
                BinOp::Add,
                copy(lane_u32),
                c32((iter * stage.workgroup_lanes) as u32),
            )
        };
        let clamped_u32 = if total_words.is_multiple_of(stage.workgroup_lanes) {
            slot_u32
        } else {
            bin(
                e,
                Ty::U32,
                BinOp::Min,
                copy(slot_u32),
                c32((total_words - 1) as u32),
            )
        };
        emit_stage_raw_weight_word(e, stage, clamped_u32);
    }
}

/// Evaluate `layout.bit(idx)` as a `Ty::Usize` bit offset within a staged block (byte 0 aligned).
fn emit_bit_layout(e: &mut Emit, layout: &BitLayout, idx: Local) -> Local {
    emit_piecewise(e, layout.segments, idx, |e, segment, relative| {
        let mut bit = e.let_(Ty::Usize, Rvalue::Use(cu(segment.base as usize)));
        let mut remaining = relative;
        for digit in segment.digits.iter().rev() {
            let extent = digit.extent as usize;
            let stride = digit.stride as usize;
            if stride != 0 {
                let this_digit = bin(e, Ty::Usize, BinOp::Rem, copy(remaining), cu(extent));
                let contrib = if stride == 1 {
                    this_digit
                } else {
                    bin(e, Ty::Usize, BinOp::Mul, copy(this_digit), cu(stride))
                };
                bit = bin(e, Ty::Usize, BinOp::Add, copy(bit), copy(contrib));
            }
            remaining = bin(e, Ty::Usize, BinOp::Div, copy(remaining), cu(extent));
        }
        bit
    })
}

fn emit_piecewise(
    e: &mut Emit,
    segments: &[Segment],
    idx: Local,
    mut body: impl FnMut(&mut Emit, &Segment, Local) -> Local,
) -> Local {
    debug_assert!(!segments.is_empty());
    if segments.len() == 1 {
        return body(e, &segments[0], idx);
    }
    let mut start = 0usize;
    let mut result: Option<Local> = None;
    for segment in segments {
        let extent = segment.extent() as usize;
        let rel = if start == 0 {
            idx
        } else {
            let ge = bin(e, Ty::Bool, BinOp::Ge, copy(idx), cu(start));
            let diff = bin(e, Ty::Usize, BinOp::Sub, copy(idx), cu(start));
            let z = e.let_(Ty::Usize, Rvalue::Use(cu(0)));
            e.let_(
                Ty::Usize,
                Rvalue::Select {
                    condition: copy(ge),
                    if_true: copy(diff),
                    if_false: copy(z),
                },
            )
        };
        let val = body(e, segment, rel);
        result = Some(match result {
            None => val,
            Some(prev) => {
                let in_seg = bin(e, Ty::Bool, BinOp::Ge, copy(idx), cu(start));
                e.let_(
                    Ty::Usize,
                    Rvalue::Select {
                        condition: copy(in_seg),
                        if_true: copy(val),
                        if_false: copy(prev),
                    },
                )
            }
        });
        start += extent;
    }
    result.expect("at least one segment")
}

/// Read `width` bits at runtime bit offset `bit` inside the block stored at `col_base_word` in
/// `w_lds_array`. Uses a single LDS read whenever static analysis proves the piece never straddles
/// a 32-bit word boundary.
fn read_lds_bits(
    e: &mut Emit,
    w_lds_array: u8,
    col_base_word: Local,
    bit: Local,
    width: u32,
    can_straddle: bool,
    words_per_block: usize,
) -> Local {
    let word_off = bin(e, Ty::Usize, BinOp::Div, copy(bit), cu(32));
    let bit_in_word_us = bin(e, Ty::Usize, BinOp::Rem, copy(bit), cu(32));
    let bit_in_word = e.let_(
        Ty::U32,
        Rvalue::Cast {
            to: Ty::U32,
            operand: copy(bit_in_word_us),
        },
    );
    let idx0 = bin(
        e,
        Ty::Usize,
        BinOp::Add,
        copy(col_base_word),
        copy(word_off),
    );
    let lo = e.read_lds(Ty::U32, w_lds_array, copy(idx0));
    let raw = if !can_straddle {
        bin(e, Ty::U32, BinOp::Shr, copy(lo), copy(bit_in_word))
    } else {
        let next_off = bin(e, Ty::Usize, BinOp::Add, copy(word_off), cu(1));
        let clamped_next = bin(
            e,
            Ty::Usize,
            BinOp::Min,
            copy(next_off),
            cu(words_per_block - 1),
        );
        let idx1 = bin(
            e,
            Ty::Usize,
            BinOp::Add,
            copy(col_base_word),
            copy(clamped_next),
        );
        let hi = e.read_lds(Ty::U32, w_lds_array, copy(idx1));
        let lo_shifted = bin(e, Ty::U32, BinOp::Shr, copy(lo), copy(bit_in_word));
        let is_zero = bin(e, Ty::Bool, BinOp::Eq, copy(bit_in_word), c32(0));
        let zero_u32 = e.let_(Ty::U32, Rvalue::Use(c32(0)));
        let inv_raw = bin(e, Ty::U32, BinOp::Sub, c32(32), copy(bit_in_word));
        let inv_shift = e.let_(
            Ty::U32,
            Rvalue::Select {
                condition: copy(is_zero),
                if_true: copy(zero_u32),
                if_false: copy(inv_raw),
            },
        );
        let hi_shifted = bin(e, Ty::U32, BinOp::Shl, copy(hi), copy(inv_shift));
        let hi_part = e.let_(
            Ty::U32,
            Rvalue::Select {
                condition: copy(is_zero),
                if_true: copy(zero_u32),
                if_false: copy(hi_shifted),
            },
        );
        bin(e, Ty::U32, BinOp::BitOr, copy(lo_shifted), copy(hi_part))
    };
    if width == 32 {
        raw
    } else {
        let mask = (1u32 << width) - 1;
        bin(e, Ty::U32, BinOp::BitAnd, copy(raw), c32(mask))
    }
}

/// Whether `piece` can ever straddle a 32-bit word boundary for any element in `0..values`.
fn piece_can_straddle(layout: BlockLayout, piece: &Piece) -> bool {
    (0..layout.values as u32).any(|i| (piece.layout.bit(i) % 32) + piece.width > 32)
}

/// Whether `piece` is byte-strided across every 4-element group (`k0 % 4 == 0`):
/// `bit(k0 + j) == bit(k0) + 8 * j` for `j = 1, 2, 3` and `(bit(k0) % 8) + width <= 8`.
/// Returns `Some((const_byte_rem, const_intra_bit))` if so.
fn piece_byte_strided_4(layout: BlockLayout, piece: &Piece) -> Option<(Option<u32>, Option<u32>)> {
    let mut byte_rem: Option<Option<u32>> = None;
    let mut intra_bit: Option<Option<u32>> = None;
    for k0 in (0..layout.values as u32).step_by(4) {
        let b0 = piece.layout.bit(k0);
        if (b0 % 8) + piece.width > 8 {
            return None;
        }
        for j in 1..4u32 {
            if piece.layout.bit(k0 + j) != b0 + 8 * j {
                return None;
            }
        }
        let br = (b0 / 8) % 4;
        let ib = b0 % 8;
        byte_rem = Some(match byte_rem {
            None => Some(br),
            Some(Some(prev)) if prev == br => Some(br),
            _ => None,
        });
        intra_bit = Some(match intra_bit {
            None => Some(ib),
            Some(Some(prev)) if prev == ib => Some(ib),
            _ => None,
        });
    }
    Some((byte_rem.flatten(), intra_bit.flatten()))
}

/// Unpack 4 consecutive signed `int8` weight codes `q_w[local_k0 .. local_k0 + 4]` (packed into
/// one little-endian `Ty::U32` `s8x4` word) directly from raw packed-block LDS `w_lds_array` at
/// `col_base_word`.
///
/// `local_k0` must be a multiple of 4 in `0..info.layout.values`.
pub(crate) fn emit_unpack_s8x4_from_lds(
    e: &mut Emit,
    info: &Q8_1BlockInfo,
    w_lds_array: u8,
    col_base_word: Local,
    local_k0: Local,
) -> Local {
    let mut packed_u8: Option<Local> = None;
    let mut below = 0u32;

    for piece in info.codes.pieces {
        let piece_word =
            if let Some((const_br, const_ib)) = piece_byte_strided_4(info.layout, piece) {
                let bit0 = emit_bit_layout(e, &piece.layout, local_k0);
                let byte0 = bin(e, Ty::Usize, BinOp::Div, copy(bit0), cu(8));
                let word_off = bin(e, Ty::Usize, BinOp::Div, copy(byte0), cu(4));
                let idx0 = bin(
                    e,
                    Ty::Usize,
                    BinOp::Add,
                    copy(col_base_word),
                    copy(word_off),
                );
                let w_lo = e.read_lds(Ty::U32, w_lds_array, copy(idx0));
                let bytes4 = match const_br {
                    Some(0) => w_lo,
                    Some(r) => {
                        let idx1 = bin(e, Ty::Usize, BinOp::Add, copy(idx0), cu(1));
                        let w_hi = e.read_lds(Ty::U32, w_lds_array, copy(idx1));
                        let lo_s = bin(e, Ty::U32, BinOp::Shr, copy(w_lo), c32(r * 8));
                        let hi_s = bin(e, Ty::U32, BinOp::Shl, copy(w_hi), c32(32 - r * 8));
                        bin(e, Ty::U32, BinOp::BitOr, copy(lo_s), copy(hi_s))
                    }
                    None => {
                        let br_us = bin(e, Ty::Usize, BinOp::Rem, copy(byte0), cu(4));
                        let br_u32 = e.let_(
                            Ty::U32,
                            Rvalue::Cast {
                                to: Ty::U32,
                                operand: copy(br_us),
                            },
                        );
                        let shift = bin(e, Ty::U32, BinOp::Shl, copy(br_u32), c32(3));
                        let next_off = bin(e, Ty::Usize, BinOp::Add, copy(word_off), cu(1));
                        let clamped_next = bin(
                            e,
                            Ty::Usize,
                            BinOp::Min,
                            copy(next_off),
                            cu(info.words_per_block - 1),
                        );
                        let idx1 = bin(
                            e,
                            Ty::Usize,
                            BinOp::Add,
                            copy(col_base_word),
                            copy(clamped_next),
                        );
                        let w_hi = e.read_lds(Ty::U32, w_lds_array, copy(idx1));
                        let lo_s = bin(e, Ty::U32, BinOp::Shr, copy(w_lo), copy(shift));
                        let is_z = bin(e, Ty::Bool, BinOp::Eq, copy(shift), c32(0));
                        let z = e.let_(Ty::U32, Rvalue::Use(c32(0)));
                        let inv_raw = bin(e, Ty::U32, BinOp::Sub, c32(32), copy(shift));
                        let inv = e.let_(
                            Ty::U32,
                            Rvalue::Select {
                                condition: copy(is_z),
                                if_true: copy(z),
                                if_false: copy(inv_raw),
                            },
                        );
                        let hi_s = bin(e, Ty::U32, BinOp::Shl, copy(w_hi), copy(inv));
                        let hi_p = e.let_(
                            Ty::U32,
                            Rvalue::Select {
                                condition: copy(is_z),
                                if_true: copy(z),
                                if_false: copy(hi_s),
                            },
                        );
                        bin(e, Ty::U32, BinOp::BitOr, copy(lo_s), copy(hi_p))
                    }
                };
                if piece.width == 8 {
                    bytes4
                } else {
                    let shifted = match const_ib {
                        Some(0) => bytes4,
                        Some(ib) => bin(e, Ty::U32, BinOp::Shr, copy(bytes4), c32(ib)),
                        None => {
                            let ib_us = bin(e, Ty::Usize, BinOp::Rem, copy(bit0), cu(8));
                            let ib_u32 = e.let_(
                                Ty::U32,
                                Rvalue::Cast {
                                    to: Ty::U32,
                                    operand: copy(ib_us),
                                },
                            );
                            bin(e, Ty::U32, BinOp::Shr, copy(bytes4), copy(ib_u32))
                        }
                    };
                    let mask_4 = ((1u32 << piece.width) - 1) * 0x0101_0101;
                    bin(e, Ty::U32, BinOp::BitAnd, copy(shifted), c32(mask_4))
                }
            } else {
                // General non-byte-strided piece (e.g. Q5_0/Q5_1 1-bit qh): extract 4 elements into
                // byte lanes 0..4.
                let can_straddle = piece_can_straddle(info.layout, piece);
                let mut acc: Option<Local> = None;
                for j in 0..4usize {
                    let k_j = if j == 0 {
                        local_k0
                    } else {
                        bin(e, Ty::Usize, BinOp::Add, copy(local_k0), cu(j))
                    };
                    let bit_j = emit_bit_layout(e, &piece.layout, k_j);
                    let v_j = read_lds_bits(
                        e,
                        w_lds_array,
                        col_base_word,
                        bit_j,
                        piece.width,
                        can_straddle,
                        info.words_per_block,
                    );
                    let lane_v = if j == 0 {
                        v_j
                    } else {
                        bin(e, Ty::U32, BinOp::Shl, copy(v_j), c32((j * 8) as u32))
                    };
                    acc = Some(match acc {
                        None => lane_v,
                        Some(prev) => bin(e, Ty::U32, BinOp::BitOr, copy(prev), copy(lane_v)),
                    });
                }
                acc.expect("4 elements")
            };

        let positioned = if below == 0 {
            piece_word
        } else {
            bin(e, Ty::U32, BinOp::Shl, copy(piece_word), c32(below))
        };
        packed_u8 = Some(match packed_u8 {
            None => positioned,
            Some(prev) => bin(e, Ty::U32, BinOp::BitOr, copy(prev), copy(positioned)),
        });
        below += piece.width;
    }

    let raw = packed_u8.expect("Codes field has at least one piece");
    apply_codes_encoding(e, info, raw, below)
}

/// Apply `info.codes.encoding` (unsigned offset or sign extension) across all 4 packed byte lanes.
fn apply_codes_encoding(e: &mut Emit, info: &Q8_1BlockInfo, raw: Local, below: u32) -> Local {
    match info.codes.encoding {
        FieldEncoding::Unsigned { offset: 0 } => raw,
        FieldEncoding::Unsigned { offset } if offset < 0 => {
            // SWAR bytewise offset add without inter-byte borrow:
            // raw_j + offset in [-128, 127] => raw_j + (128 + offset) in [0, 255] => XOR 0x80.
            let bias = u32::try_from(128 + offset).expect("Q8_1 offset in -128..0");
            let bias_4 = bias * 0x0101_0101;
            let shifted = bin(e, Ty::U32, BinOp::Add, copy(raw), c32(bias_4));
            bin(e, Ty::U32, BinOp::BitXor, copy(shifted), c32(0x8080_8080))
        }
        FieldEncoding::Unsigned { offset } => {
            let off_4 = (offset as u32) * 0x0101_0101;
            bin(e, Ty::U32, BinOp::Add, copy(raw), c32(off_4))
        }
        FieldEncoding::Signed => {
            if below >= 8 {
                raw
            } else {
                let sign_bit = 1u32 << (below - 1);
                let s4 = sign_bit * 0x0101_0101;
                let bias_4 = (128 - sign_bit) * 0x0101_0101;
                let flipped = bin(e, Ty::U32, BinOp::BitXor, copy(raw), c32(s4));
                let biased = bin(e, Ty::U32, BinOp::Add, copy(flipped), c32(bias_4));
                bin(e, Ty::U32, BinOp::BitXor, copy(biased), c32(0x8080_8080))
            }
        }
        other => unreachable!("Q8_1 integer Codes field has encoding {other:?}"),
    }
}

/// Read `width` bits at compile-time bit offset `bit` inside `w_lds_array` starting at
/// `col_base_word` with zero runtime `Div`/`Rem`.
fn read_lds_bits_const(
    e: &mut Emit,
    w_lds_array: u8,
    col_base_word: Local,
    bit: u32,
    width: u32,
) -> Local {
    let word_off = (bit / 32) as usize;
    let bit_in_word = bit % 32;
    let idx0 = if word_off == 0 {
        col_base_word
    } else {
        bin(e, Ty::Usize, BinOp::Add, copy(col_base_word), cu(word_off))
    };
    let lo = e.read_lds(Ty::U32, w_lds_array, copy(idx0));
    let raw = if bit_in_word + width <= 32 {
        if bit_in_word == 0 {
            lo
        } else {
            bin(e, Ty::U32, BinOp::Shr, copy(lo), c32(bit_in_word))
        }
    } else {
        let idx1 = bin(
            e,
            Ty::Usize,
            BinOp::Add,
            copy(col_base_word),
            cu(word_off + 1),
        );
        let hi = e.read_lds(Ty::U32, w_lds_array, copy(idx1));
        let lo_s = bin(e, Ty::U32, BinOp::Shr, copy(lo), c32(bit_in_word));
        let hi_s = bin(e, Ty::U32, BinOp::Shl, copy(hi), c32(32 - bit_in_word));
        bin(e, Ty::U32, BinOp::BitOr, copy(lo_s), copy(hi_s))
    };
    if width == 32 || bit_in_word + width == 32 {
        raw
    } else {
        let mask = (1u32 << width) - 1;
        bin(e, Ty::U32, BinOp::BitAnd, copy(raw), c32(mask))
    }
}

/// Read `width` bits at runtime `Ty::U32` bit offset `bit_u32` inside `w_lds_array` using shifts
/// and masks (`>> 5`, `& 31`), avoiding any 64-bit `Ty::Usize` `Div`/`Rem`.
fn read_lds_bits_u32(
    e: &mut Emit,
    w_lds_array: u8,
    col_base_word: Local,
    bit_u32: Local,
    width: u32,
    can_straddle: bool,
    words_per_block: usize,
) -> Local {
    let word_off_u32 = bin(e, Ty::U32, BinOp::Shr, copy(bit_u32), c32(5));
    let bit_in_word = bin(e, Ty::U32, BinOp::BitAnd, copy(bit_u32), c32(31));
    let word_off = e.let_(
        Ty::Usize,
        Rvalue::Cast {
            to: Ty::Usize,
            operand: copy(word_off_u32),
        },
    );
    let idx0 = bin(
        e,
        Ty::Usize,
        BinOp::Add,
        copy(col_base_word),
        copy(word_off),
    );
    let lo = e.read_lds(Ty::U32, w_lds_array, copy(idx0));
    let raw = if !can_straddle {
        bin(e, Ty::U32, BinOp::Shr, copy(lo), copy(bit_in_word))
    } else {
        let next_off = bin(e, Ty::Usize, BinOp::Add, copy(word_off), cu(1));
        let clamped_next = bin(
            e,
            Ty::Usize,
            BinOp::Min,
            copy(next_off),
            cu(words_per_block - 1),
        );
        let idx1 = bin(
            e,
            Ty::Usize,
            BinOp::Add,
            copy(col_base_word),
            copy(clamped_next),
        );
        let hi = e.read_lds(Ty::U32, w_lds_array, copy(idx1));
        let lo_shifted = bin(e, Ty::U32, BinOp::Shr, copy(lo), copy(bit_in_word));
        let is_zero = bin(e, Ty::Bool, BinOp::Eq, copy(bit_in_word), c32(0));
        let zero_u32 = e.let_(Ty::U32, Rvalue::Use(c32(0)));
        let inv_raw = bin(e, Ty::U32, BinOp::Sub, c32(32), copy(bit_in_word));
        let inv_shift = e.let_(
            Ty::U32,
            Rvalue::Select {
                condition: copy(is_zero),
                if_true: copy(zero_u32),
                if_false: copy(inv_raw),
            },
        );
        let hi_shifted = bin(e, Ty::U32, BinOp::Shl, copy(hi), copy(inv_shift));
        let hi_part = e.let_(
            Ty::U32,
            Rvalue::Select {
                condition: copy(is_zero),
                if_true: copy(zero_u32),
                if_false: copy(hi_shifted),
            },
        );
        bin(e, Ty::U32, BinOp::BitOr, copy(lo_shifted), copy(hi_part))
    };
    if width == 32 {
        raw
    } else {
        let mask = (1u32 << width) - 1;
        bin(e, Ty::U32, BinOp::BitAnd, copy(raw), c32(mask))
    }
}

/// Unpack 4 consecutive signed `int8` weight codes `q_w[const_k0 .. const_k0 + 4]` at a
/// compile-time constant `const_k0` directly from `w_lds_array` with zero runtime `Div`/`Rem`.
pub(crate) fn emit_unpack_s8x4_const(
    e: &mut Emit,
    info: &Q8_1BlockInfo,
    w_lds_array: u8,
    col_base_word: Local,
    const_k0: u32,
) -> Local {
    let mut packed_u8: Option<Local> = None;
    let mut below = 0u32;

    for piece in info.codes.pieces {
        let b: [u32; 4] = [0, 1, 2, 3].map(|j| piece.layout.bit(const_k0 + j));
        let byte_strided = (b[0] % 8) + piece.width <= 8
            && b[1] == b[0] + 8
            && b[2] == b[0] + 16
            && b[3] == b[0] + 24;
        let piece_word = if byte_strided {
            let byte0 = b[0] / 8;
            let word_off = (byte0 / 4) as usize;
            let byte_rem = byte0 % 4;
            let intra_bit = b[0] % 8;
            let idx0 = if word_off == 0 {
                col_base_word
            } else {
                bin(e, Ty::Usize, BinOp::Add, copy(col_base_word), cu(word_off))
            };
            let w_lo = e.read_lds(Ty::U32, w_lds_array, copy(idx0));
            let bytes4 = if byte_rem == 0 {
                w_lo
            } else {
                let idx1 = bin(
                    e,
                    Ty::Usize,
                    BinOp::Add,
                    copy(col_base_word),
                    cu(word_off + 1),
                );
                let w_hi = e.read_lds(Ty::U32, w_lds_array, copy(idx1));
                let lo_s = bin(e, Ty::U32, BinOp::Shr, copy(w_lo), c32(byte_rem * 8));
                let hi_s = bin(e, Ty::U32, BinOp::Shl, copy(w_hi), c32(32 - byte_rem * 8));
                bin(e, Ty::U32, BinOp::BitOr, copy(lo_s), copy(hi_s))
            };
            if piece.width == 8 {
                bytes4
            } else {
                let shifted = if intra_bit == 0 {
                    bytes4
                } else {
                    bin(e, Ty::U32, BinOp::Shr, copy(bytes4), c32(intra_bit))
                };
                let mask_4 = ((1u32 << piece.width) - 1) * 0x0101_0101;
                bin(e, Ty::U32, BinOp::BitAnd, copy(shifted), c32(mask_4))
            }
        } else {
            let mut acc: Option<Local> = None;
            for (j, &bit_j) in b.iter().enumerate() {
                let v_j = read_lds_bits_const(e, w_lds_array, col_base_word, bit_j, piece.width);
                let lane_v = if j == 0 {
                    v_j
                } else {
                    bin(e, Ty::U32, BinOp::Shl, copy(v_j), c32((j * 8) as u32))
                };
                acc = Some(match acc {
                    None => lane_v,
                    Some(prev) => bin(e, Ty::U32, BinOp::BitOr, copy(prev), copy(lane_v)),
                });
            }
            acc.expect("4 elements")
        };

        let positioned = if below == 0 {
            piece_word
        } else {
            bin(e, Ty::U32, BinOp::Shl, copy(piece_word), c32(below))
        };
        packed_u8 = Some(match packed_u8 {
            None => positioned,
            Some(prev) => bin(e, Ty::U32, BinOp::BitOr, copy(prev), copy(positioned)),
        });
        below += piece.width;
    }

    let raw = packed_u8.expect("Codes field has at least one piece");
    apply_codes_encoding(e, info, raw, below)
}

/// Unpack 4 consecutive signed `int8` weight codes `q_w[const_k_half + 4 * tid .. + 4]` for
/// `LaneMap::NvptxM16N8K16` (`tid` in `0..4`) directly from `w_lds_array` using compile-time
/// bit-layout analysis and `Ty::U32` arithmetic (zero `Ty::Usize` `Div`/`Rem`).
pub(crate) fn emit_unpack_s8x4_const_half_tid(
    e: &mut Emit,
    info: &Q8_1BlockInfo,
    w_lds_array: u8,
    col_base_word: Local,
    const_k_half: u32,
    tid_u32: Local,
    tid_us: Local,
) -> Local {
    let mut packed_u8: Option<Local> = None;
    let mut below = 0u32;

    for piece in info.codes.pieces {
        let b: [[u32; 4]; 4] = std::array::from_fn(|t| {
            std::array::from_fn(|j| piece.layout.bit(const_k_half + (t * 4 + j) as u32))
        });
        let base_bit = b[0][0];
        let byte_strided_linear = (base_bit % 8) + piece.width <= 8
            && (0..4usize).all(|t| {
                (0..4usize).all(|j| b[t][j] == base_bit + (t as u32) * 32 + (j as u32) * 8)
            });

        let piece_word = if byte_strided_linear {
            let byte0 = base_bit / 8;
            let word0 = (byte0 / 4) as usize;
            let byte_rem = byte0 % 4;
            let intra_bit = base_bit % 8;
            let base_w = if word0 == 0 {
                col_base_word
            } else {
                bin(e, Ty::Usize, BinOp::Add, copy(col_base_word), cu(word0))
            };
            let idx0 = bin(e, Ty::Usize, BinOp::Add, copy(base_w), copy(tid_us));
            let w_lo = e.read_lds(Ty::U32, w_lds_array, copy(idx0));
            let bytes4 = if byte_rem == 0 {
                w_lo
            } else {
                let idx1 = bin(e, Ty::Usize, BinOp::Add, copy(idx0), cu(1));
                let w_hi = e.read_lds(Ty::U32, w_lds_array, copy(idx1));
                let lo_s = bin(e, Ty::U32, BinOp::Shr, copy(w_lo), c32(byte_rem * 8));
                let hi_s = bin(e, Ty::U32, BinOp::Shl, copy(w_hi), c32(32 - byte_rem * 8));
                bin(e, Ty::U32, BinOp::BitOr, copy(lo_s), copy(hi_s))
            };
            if piece.width == 8 {
                bytes4
            } else {
                let shifted = if intra_bit == 0 {
                    bytes4
                } else {
                    bin(e, Ty::U32, BinOp::Shr, copy(bytes4), c32(intra_bit))
                };
                let mask_4 = ((1u32 << piece.width) - 1) * 0x0101_0101;
                bin(e, Ty::U32, BinOp::BitAnd, copy(shifted), c32(mask_4))
            }
        } else {
            let mut acc: Option<Local> = None;
            for j in 0..4usize {
                let can_straddle = (0..4usize).any(|t| (b[t][j] % 32) + piece.width > 32);
                let step_t = b[1][j].wrapping_sub(b[0][j]);
                let linear_t = (0..4usize)
                    .all(|t| b[t][j] == b[0][j].wrapping_add(step_t.wrapping_mul(t as u32)));
                let bit_u32 = if linear_t {
                    if step_t == 0 {
                        e.let_(Ty::U32, Rvalue::Use(c32(b[0][j])))
                    } else {
                        let off = if step_t == 1 {
                            tid_u32
                        } else {
                            bin(e, Ty::U32, BinOp::Mul, copy(tid_u32), c32(step_t))
                        };
                        if b[0][j] == 0 {
                            off
                        } else {
                            bin(e, Ty::U32, BinOp::Add, copy(off), c32(b[0][j]))
                        }
                    }
                } else {
                    let mut val = e.let_(Ty::U32, Rvalue::Use(c32(b[0][j])));
                    for (t, row) in b.iter().enumerate().skip(1) {
                        let is_t = bin(e, Ty::Bool, BinOp::Eq, copy(tid_u32), c32(t as u32));
                        let bt = e.let_(Ty::U32, Rvalue::Use(c32(row[j])));
                        val = e.let_(
                            Ty::U32,
                            Rvalue::Select {
                                condition: copy(is_t),
                                if_true: copy(bt),
                                if_false: copy(val),
                            },
                        );
                    }
                    val
                };
                let v_j = read_lds_bits_u32(
                    e,
                    w_lds_array,
                    col_base_word,
                    bit_u32,
                    piece.width,
                    can_straddle,
                    info.words_per_block,
                );
                let lane_v = if j == 0 {
                    v_j
                } else {
                    bin(e, Ty::U32, BinOp::Shl, copy(v_j), c32((j * 8) as u32))
                };
                acc = Some(match acc {
                    None => lane_v,
                    Some(prev) => bin(e, Ty::U32, BinOp::BitOr, copy(prev), copy(lane_v)),
                });
            }
            acc.expect("4 elements")
        };

        let positioned = if below == 0 {
            piece_word
        } else {
            bin(e, Ty::U32, BinOp::Shl, copy(piece_word), c32(below))
        };
        packed_u8 = Some(match packed_u8 {
            None => positioned,
            Some(prev) => bin(e, Ty::U32, BinOp::BitOr, copy(prev), copy(positioned)),
        });
        below += piece.width;
    }

    let raw = packed_u8.expect("Codes field has at least one piece");
    apply_codes_encoding(e, info, raw, below)
}

/// Decode one scalar field (`Scale`, `SubScale`, `Min`, or `SubMin`) from raw packed-block LDS
/// `w_lds_array` at `(col_base_word, local_k0)` into `Ty::F32`.
fn decode_lds_factor_field(
    e: &mut Emit,
    info: &Q8_1BlockInfo,
    w_lds_array: u8,
    col_base_word: Local,
    field: &Field,
    local_k0: Local,
    conversions: RoundingConversions,
) -> Local {
    let mut bits: Option<Local> = None;
    let mut below = 0u32;
    for piece in field.pieces {
        let bit = emit_bit_layout(e, &piece.layout, local_k0);
        let can_straddle = piece_can_straddle(info.layout, piece);
        let p_bits = read_lds_bits(
            e,
            w_lds_array,
            col_base_word,
            bit,
            piece.width,
            can_straddle,
            info.words_per_block,
        );
        let shifted = if below == 0 {
            p_bits
        } else {
            bin(e, Ty::U32, BinOp::Shl, copy(p_bits), c32(below))
        };
        bits = Some(match bits {
            None => shifted,
            Some(prev) => bin(e, Ty::U32, BinOp::BitOr, copy(prev), copy(shifted)),
        });
        below += piece.width;
    }
    let raw = bits.expect("factor field has at least one piece");
    decode_factor_raw_to_f32(e, field.encoding, raw, below, conversions)
}

/// Convert raw extracted factor bits to `Ty::F32` according to `encoding`.
fn decode_factor_raw_to_f32(
    e: &mut Emit,
    encoding: FieldEncoding,
    raw: Local,
    below: u32,
    conversions: RoundingConversions,
) -> Local {
    match encoding {
        FieldEncoding::Float(FloatFormat::F16) => emit_f16_bits_to_f32(e, conversions, raw),
        FieldEncoding::Float(FloatFormat::Bf16) => {
            let widened = bin(e, Ty::U32, BinOp::Shl, copy(raw), c32(16));
            e.let_(
                Ty::F32,
                Rvalue::Bitcast {
                    to: Ty::F32,
                    operand: copy(widened),
                },
            )
        }
        FieldEncoding::Float(FloatFormat::F32) => e.let_(
            Ty::F32,
            Rvalue::Bitcast {
                to: Ty::F32,
                operand: copy(raw),
            },
        ),
        FieldEncoding::Unsigned { offset: 0 } => e.let_(
            Ty::F32,
            Rvalue::Cast {
                to: Ty::F32,
                operand: copy(raw),
            },
        ),
        FieldEncoding::Unsigned { offset } => {
            let as_i32 = e.let_(
                Ty::I32,
                Rvalue::Bitcast {
                    to: Ty::I32,
                    operand: copy(raw),
                },
            );
            let shifted = bin(
                e,
                Ty::I32,
                BinOp::Add,
                copy(as_i32),
                Operand::Const(Constant::I32(offset)),
            );
            e.let_(
                Ty::F32,
                Rvalue::Cast {
                    to: Ty::F32,
                    operand: copy(shifted),
                },
            )
        }
        FieldEncoding::Signed => {
            let unused = 32 - below;
            let shl = if unused == 0 {
                raw
            } else {
                bin(e, Ty::U32, BinOp::Shl, copy(raw), c32(unused))
            };
            let as_i32 = e.let_(
                Ty::I32,
                Rvalue::Bitcast {
                    to: Ty::I32,
                    operand: copy(shl),
                },
            );
            let sext = if unused == 0 {
                as_i32
            } else {
                bin(
                    e,
                    Ty::I32,
                    BinOp::Shr,
                    copy(as_i32),
                    Operand::Const(Constant::I32(unused as i32)),
                )
            };
            e.let_(
                Ty::F32,
                Rvalue::Cast {
                    to: Ty::F32,
                    operand: copy(sext),
                },
            )
        }
        other => unreachable!("unsupported Q8_1 factor encoding {other:?}"),
    }
}

fn field_is_block_constant(info: &Q8_1BlockInfo, field: &Field) -> bool {
    field
        .pieces
        .iter()
        .all(|p| p.layout.constant_run() as usize >= info.layout.values)
}

/// Decode one scalar factor field at compile-time element offset `const_k0` directly from
/// `w_lds_array` with zero runtime `Div`/`Rem`.
fn decode_lds_factor_field_const(
    e: &mut Emit,
    w_lds_array: u8,
    col_base_word: Local,
    field: &Field,
    const_k0: u32,
    conversions: RoundingConversions,
) -> Local {
    let mut bits: Option<Local> = None;
    let mut below = 0u32;
    for piece in field.pieces {
        let bit = piece.layout.bit(const_k0);
        let p_bits = read_lds_bits_const(e, w_lds_array, col_base_word, bit, piece.width);
        let shifted = if below == 0 {
            p_bits
        } else {
            bin(e, Ty::U32, BinOp::Shl, copy(p_bits), c32(below))
        };
        bits = Some(match bits {
            None => shifted,
            Some(prev) => bin(e, Ty::U32, BinOp::BitOr, copy(prev), copy(shifted)),
        });
        below += piece.width;
    }
    let raw = bits.expect("factor field has at least one piece");
    decode_factor_raw_to_f32(e, field.encoding, raw, below, conversions)
}

/// Hoist block-wide `Scale` and `Min` headers (for fields with `constant_run() >= values`) once
/// per `wb` for one owned weight column.
pub(crate) fn emit_hoist_block_factors(
    e: &mut Emit,
    info: &Q8_1BlockInfo,
    w_lds_array: u8,
    col_base_word: Local,
    conversions: RoundingConversions,
) -> HoistedColFactors {
    let scale = info
        .scale
        .as_ref()
        .filter(|f| field_is_block_constant(info, f))
        .map(|f| decode_lds_factor_field_const(e, w_lds_array, col_base_word, f, 0, conversions));
    let signed_min = info
        .min
        .as_ref()
        .filter(|f| field_is_block_constant(info, f))
        .and_then(|f| {
            let m = decode_lds_factor_field_const(e, w_lds_array, col_base_word, f, 0, conversions);
            match info.min_sign {
                Some(MinSign::Add) => Some(m),
                Some(MinSign::Subtract) => {
                    Some(e.let_(Ty::F32, Rvalue::UnaryOp(poot_kernel_ir::UnOp::Neg, copy(m))))
                }
                None => None,
            }
        });
    HoistedColFactors { scale, signed_min }
}

/// Decode `(scale_w, signed_min_w)` at compile-time element offset `const_k0` reusing any
/// block-constant `hoisted` headers.
pub(crate) fn emit_decode_subblock_factors_const(
    e: &mut Emit,
    info: &Q8_1BlockInfo,
    w_lds_array: u8,
    col_base_word: Local,
    hoisted: HoistedColFactors,
    const_k0: u32,
    conversions: RoundingConversions,
) -> SubBlockFactors {
    let s0 = hoisted.scale.or_else(|| {
        info.scale.as_ref().map(|f| {
            decode_lds_factor_field_const(e, w_lds_array, col_base_word, f, const_k0, conversions)
        })
    });
    let s1 = info.sub_scale.as_ref().map(|f| {
        decode_lds_factor_field_const(e, w_lds_array, col_base_word, f, const_k0, conversions)
    });
    let scale_w = factor_product(e, s0, s1)
        .unwrap_or_else(|| e.let_(Ty::F32, Rvalue::Use(Operand::Const(Constant::F32(1.0)))));

    let m1 = info.sub_min.as_ref().map(|f| {
        decode_lds_factor_field_const(e, w_lds_array, col_base_word, f, const_k0, conversions)
    });
    let signed_min_w = if let Some(hoisted_signed_m) = hoisted.signed_min {
        factor_product(e, Some(hoisted_signed_m), m1)
    } else {
        let m0 = info.min.as_ref().map(|f| {
            decode_lds_factor_field_const(e, w_lds_array, col_base_word, f, const_k0, conversions)
        });
        match (factor_product(e, m0, m1), info.min_sign) {
            (Some(m), Some(MinSign::Add)) => Some(m),
            (Some(m), Some(MinSign::Subtract)) => {
                Some(e.let_(Ty::F32, Rvalue::UnaryOp(poot_kernel_ir::UnOp::Neg, copy(m))))
            }
            _ => None,
        }
    };

    SubBlockFactors {
        scale_w,
        signed_min_w,
    }
}

fn factor_product(e: &mut Emit, lhs: Option<Local>, rhs: Option<Local>) -> Option<Local> {
    match (lhs, rhs) {
        (Some(a), Some(b)) => Some(bin(e, Ty::F32, BinOp::Mul, copy(a), copy(b))),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

/// Decode `(scale_w, signed_min_w)` for weight column `col_base_word` at sub-block index
/// `local_k0` directly from `w_lds_array`.
pub(crate) fn emit_decode_subblock_factors(
    e: &mut Emit,
    info: &Q8_1BlockInfo,
    w_lds_array: u8,
    col_base_word: Local,
    local_k0: Local,
    conversions: RoundingConversions,
) -> SubBlockFactors {
    let s0 = info.scale.as_ref().map(|f| {
        decode_lds_factor_field(
            e,
            info,
            w_lds_array,
            col_base_word,
            f,
            local_k0,
            conversions,
        )
    });
    let s1 = info.sub_scale.as_ref().map(|f| {
        decode_lds_factor_field(
            e,
            info,
            w_lds_array,
            col_base_word,
            f,
            local_k0,
            conversions,
        )
    });
    let scale_w = factor_product(e, s0, s1)
        .unwrap_or_else(|| e.let_(Ty::F32, Rvalue::Use(Operand::Const(Constant::F32(1.0)))));

    let m0 = info.min.as_ref().map(|f| {
        decode_lds_factor_field(
            e,
            info,
            w_lds_array,
            col_base_word,
            f,
            local_k0,
            conversions,
        )
    });
    let m1 = info.sub_min.as_ref().map(|f| {
        decode_lds_factor_field(
            e,
            info,
            w_lds_array,
            col_base_word,
            f,
            local_k0,
            conversions,
        )
    });
    let signed_min_w = match (factor_product(e, m0, m1), info.min_sign) {
        (Some(m), Some(MinSign::Add)) => Some(m),
        (Some(m), Some(MinSign::Subtract)) => {
            Some(e.let_(Ty::F32, Rvalue::UnaryOp(poot_kernel_ir::UnOp::Neg, copy(m))))
        }
        _ => None,
    };

    SubBlockFactors {
        scale_w,
        signed_min_w,
    }
}
