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
use crate::emit::{Emit, bin, c32, copy, cu};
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

/// Inputs for cooperative raw packed-block staging into `w_lds_array`.
pub(crate) struct RawWeightStage<'a> {
    pub(crate) info: &'a Q8_1BlockInfo,
    pub(crate) w_lds_array: u8,
    pub(crate) words_buf: Local,
    pub(crate) last_word_idx: Local,
    /// Optional byte offset of the selected expert's slab (already a multiple of 4 bytes).
    pub(crate) slab_bytes: Option<Local>,
    pub(crate) col_base: Local,
    pub(crate) block_weight_row0: Local,
    pub(crate) max_weight_row: Local,
    pub(crate) blocks_per_row: Local,
    pub(crate) wb: Local,
    pub(crate) lane: Local,
    pub(crate) edge_n: usize,
    pub(crate) workgroup_lanes: usize,
}

/// Cooperatively stage `edge_n` raw packed weight blocks for weight-block index `wb` into
/// `w_lds_array` (`edge_n * w_stride_words` `u32` words), funnel-shifting on load whenever
/// `block.bytes % 4 != 0` so every staged block starts at byte 0 in LDS.
pub(crate) fn emit_stage_raw_weight_blocks(e: &mut Emit, stage: &RawWeightStage<'_>) {
    let info = stage.info;
    let words_per_block = info.words_per_block;
    let w_stride = info.w_stride_words;
    let block_bytes = info.layout.bytes;
    let total_words = stage.edge_n * words_per_block;
    let aligned_blocks = block_bytes.is_multiple_of(4);

    for iter in 0..total_words.div_ceil(stage.workgroup_lanes) {
        let slot = if iter == 0 {
            stage.lane
        } else {
            bin(
                e,
                Ty::Usize,
                BinOp::Add,
                copy(stage.lane),
                cu(iter * stage.workgroup_lanes),
            )
        };
        let clamped_slot = if total_words.is_multiple_of(stage.workgroup_lanes) {
            slot
        } else {
            bin(e, Ty::Usize, BinOp::Min, copy(slot), cu(total_words - 1))
        };
        let col_in_tile = bin(
            e,
            Ty::Usize,
            BinOp::Div,
            copy(clamped_slot),
            cu(words_per_block),
        );
        let word_in_block = bin(
            e,
            Ty::Usize,
            BinOp::Rem,
            copy(clamped_slot),
            cu(words_per_block),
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
        let block_byte = {
            let rel = bin(e, Ty::Usize, BinOp::Mul, copy(block_idx), cu(block_bytes));
            match stage.slab_bytes {
                Some(slab) => bin(e, Ty::Usize, BinOp::Add, copy(slab), copy(rel)),
                None => rel,
            }
        };
        let word0 = bin(e, Ty::Usize, BinOp::Div, copy(block_byte), cu(4));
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
        let word_val = if aligned_blocks {
            lo
        } else {
            let byte_rem = bin(e, Ty::Usize, BinOp::Rem, copy(block_byte), cu(4));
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
        };

        let lds_idx = {
            let col_off = bin(e, Ty::Usize, BinOp::Mul, copy(col_in_tile), cu(w_stride));
            bin(e, Ty::Usize, BinOp::Add, copy(col_off), copy(word_in_block))
        };
        e.write_lds(stage.w_lds_array, copy(lds_idx), copy(word_val));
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
    match field.encoding {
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
