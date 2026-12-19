//! A small statement-accumulating builder shared by the generated contraction and packed bodies, and
//! the word-plus-bit primitives every packed field read goes through: [`BitAddr`], [`emit_read_bits`],
//! [`emit_read_narrow`] and [`emit_read_run`].

use poot_kernel_ir::{BinOp, Constant, Local, Operand, Place, Rvalue, Statement, Ty};

use crate::helpers::{Alloc, elem};

/// Accumulates the statements of one straight-line block while minting fresh locals: a field read or
/// an operand load has no branches inside it, so every `DecodePlan`/`emit_*` function appends to one
/// `Emit` and the caller (`crate::contraction`, `crate::packed`) folds the result into a
/// [`poot_kernel_ir::BasicBlock`].
pub(crate) struct Emit<'a> {
    al: &'a mut Alloc,
    stmts: Vec<Statement>,
}

impl<'a> Emit<'a> {
    pub(crate) fn new(al: &'a mut Alloc) -> Self {
        Self {
            al,
            stmts: Vec::new(),
        }
    }

    /// Consume `self`, handing back every statement emitted so far.
    pub(crate) fn take(self) -> Vec<Statement> {
        self.stmts
    }

    /// The local allocator and the statements so far, for an emitter written against them directly.
    pub(crate) fn parts(&mut self) -> (&mut Alloc, &mut Vec<Statement>) {
        (&mut *self.al, &mut self.stmts)
    }

    /// Mint a fresh local of `ty`, assign it `rvalue`, and return it.
    pub(crate) fn let_(&mut self, ty: Ty, rvalue: Rvalue) -> Local {
        let local = self.al.add(ty, false);
        self.stmts
            .push(Statement::Assign(Place::local(local), rvalue));
        local
    }

    pub(crate) fn assign(&mut self, place: Place, rvalue: Rvalue) {
        self.stmts.push(Statement::Assign(place, rvalue));
    }

    /// Mint a fresh local of `ty` that no statement assigns yet: the destination of a statement that fills it
    /// itself (a matrix-fragment load or element read), or a register a later statement rewrites (`mutable`).
    pub(crate) fn fresh(&mut self, ty: Ty, mutable: bool) -> Local {
        self.al.add(ty, mutable)
    }

    /// Append `statement` as it is.
    pub(crate) fn push(&mut self, statement: Statement) {
        self.stmts.push(statement);
    }

    /// `lds[array][idx] = value` (a workgroup-local write): the cooperative-load seam
    /// the register-tiled body (`crate::contraction`'s `tiled_body`) writes its decoded weight and activation tile elements
    /// through.
    pub(crate) fn write_lds(&mut self, array: u8, idx: Operand, value: Operand) {
        self.stmts
            .push(Statement::WorkgroupLocalWrite { idx, value, array });
    }

    /// `lds[array][idx]`, minted as a fresh `ty`-typed local: the dot-product loop's read side of
    /// [`Self::write_lds`].
    pub(crate) fn read_lds(&mut self, ty: Ty, array: u8, idx: Operand) -> Local {
        self.let_(ty, Rvalue::WorkgroupLocalRead { idx, array })
    }
}

pub(crate) fn cu(value: usize) -> Operand {
    Operand::Const(Constant::Usize(value as u64))
}

pub(crate) fn c32(value: u32) -> Operand {
    Operand::Const(Constant::U32(value))
}

pub(crate) fn copy(local: Local) -> Operand {
    Operand::Copy(Place::local(local))
}

pub(crate) fn bin(e: &mut Emit, ty: Ty, op: BinOp, a: Operand, b: Operand) -> Local {
    e.let_(ty, Rvalue::BinaryOp(op, a, b))
}

/// `metadata[index]` (a `&[u32]` shape parameter) cast to `Ty::Usize`: how a shape-generic body reads
/// a shape fact the planner passes per call instead of baking it in.
pub(crate) fn emit_read_meta(e: &mut Emit, metadata: Local, index: usize) -> Local {
    let idx = e.let_(Ty::Usize, Rvalue::Use(cu(index)));
    let word = e.let_(Ty::U32, Rvalue::Use(Operand::Copy(elem(metadata, idx))));
    e.let_(
        Ty::Usize,
        Rvalue::Cast {
            to: Ty::Usize,
            operand: copy(word),
        },
    )
}

/// Branchless `if cond { if_true } else { if_false }` over raw `u32` bit patterns: `poot-kernel-ir`
/// has no expression-level select, so every format's two-way subnormal/normal split in
/// `emit_float_decode` goes through this one XOR-mask trick (`mask` is `0` or `0xFFFF_FFFF`,
/// never treated as a numeric magnitude the way a `0`/`1` multiply-select would).
pub(crate) fn select_u32(e: &mut Emit, cond: Local, if_true: Local, if_false: Local) -> Local {
    let cond_u32 = e.let_(
        Ty::U32,
        Rvalue::Cast {
            to: Ty::U32,
            operand: copy(cond),
        },
    );
    let mask = bin(e, Ty::U32, BinOp::Sub, c32(0), copy(cond_u32));
    let differs = bin(e, Ty::U32, BinOp::BitXor, copy(if_true), copy(if_false));
    let masked = bin(e, Ty::U32, BinOp::BitAnd, copy(mask), copy(differs));
    bin(e, Ty::U32, BinOp::BitXor, copy(if_false), copy(masked))
}

/// A bit position in a `&[u32]` word buffer (`32 * word + bit`), factored into a `u32`-word base
/// index (`Ty::Usize`) and an optional bounded local bit offset (`Ty::Usize`, bounded by a single
/// block's bit width + 32) so no packed address ever multiplies a block, row, or expert index by
/// `32` or `block_bits` in 32-bit `usize` arithmetic.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BitAddr {
    pub(crate) word: Local,
    pub(crate) bit: Option<Local>,
}

impl BitAddr {
    /// Materialize the local bit offset as a `Ty::Usize` `Local` (`0` when `self.bit` is `None`).
    fn bit_or_zero(self, e: &mut Emit) -> Local {
        self.bit
            .unwrap_or_else(|| e.let_(Ty::Usize, Rvalue::Use(cu(0))))
    }

    /// Shift the address forward by `extra_words` whole `u32` words (such as an expert slab stride).
    pub(crate) fn add_words(self, e: &mut Emit, extra_words: Local) -> Self {
        Self {
            word: bin(e, Ty::Usize, BinOp::Add, copy(extra_words), copy(self.word)),
            bit: self.bit,
        }
    }

    /// Shift the address forward by a compile-time constant `delta_bits`.
    pub(crate) fn add_const(self, e: &mut Emit, delta_bits: usize) -> Self {
        if delta_bits == 0 {
            return self;
        }
        let bit = match self.bit {
            None => Some(e.let_(Ty::Usize, Rvalue::Use(cu(delta_bits)))),
            Some(b) => Some(bin(e, Ty::Usize, BinOp::Add, copy(b), cu(delta_bits))),
        };
        Self {
            word: self.word,
            bit,
        }
    }

    /// Shift the address forward by a bounded runtime bit offset `delta_bits` (e.g. an in-block field offset).
    pub(crate) fn add_local(self, e: &mut Emit, delta_bits: Local) -> Self {
        let bit = match self.bit {
            None => Some(delta_bits),
            Some(b) => Some(bin(e, Ty::Usize, BinOp::Add, copy(b), copy(delta_bits))),
        };
        Self {
            word: self.word,
            bit,
        }
    }

    /// Overflow-free word-plus-bit address of byte offset `index * stride_bytes` for any `index` whose
    /// resulting word offset `floor(index * stride_bytes / 4)` fits `Ty::Usize` (up to `u32::MAX` words
    /// = 16 GiB on 32-bit SPIR-V), without computing `index * stride_bytes` or `index * (stride_bytes * 8)`.
    pub(crate) fn from_byte_stride(e: &mut Emit, index: Local, stride_bytes: usize) -> Self {
        let words_per = stride_bytes / 4;
        let rem_bytes = stride_bytes % 4;
        let base_w = match words_per {
            0 => None,
            1 => Some(index),
            w => Some(bin(e, Ty::Usize, BinOp::Mul, copy(index), cu(w))),
        };
        let (extra_w, bit) = match rem_bytes {
            0 => (None, None),
            1 => {
                let w = bin(e, Ty::Usize, BinOp::Div, copy(index), cu(4));
                let r = bin(e, Ty::Usize, BinOp::Rem, copy(index), cu(4));
                let b = bin(e, Ty::Usize, BinOp::Mul, copy(r), cu(8));
                (Some(w), Some(b))
            }
            2 => {
                let w = bin(e, Ty::Usize, BinOp::Div, copy(index), cu(2));
                let r = bin(e, Ty::Usize, BinOp::Rem, copy(index), cu(2));
                let b = bin(e, Ty::Usize, BinOp::Mul, copy(r), cu(16));
                (Some(w), Some(b))
            }
            3 => {
                let q4 = bin(e, Ty::Usize, BinOp::Div, copy(index), cu(4));
                let q4_3 = bin(e, Ty::Usize, BinOp::Mul, copy(q4), cu(3));
                let r4 = bin(e, Ty::Usize, BinOp::Rem, copy(index), cu(4));
                let r4_3 = bin(e, Ty::Usize, BinOp::Mul, copy(r4), cu(3));
                let r_w = bin(e, Ty::Usize, BinOp::Div, copy(r4_3), cu(4));
                let w = bin(e, Ty::Usize, BinOp::Add, copy(q4_3), copy(r_w));
                let rem = bin(e, Ty::Usize, BinOp::Rem, copy(r4_3), cu(4));
                let b = bin(e, Ty::Usize, BinOp::Mul, copy(rem), cu(8));
                (Some(w), Some(b))
            }
            _ => unreachable!(),
        };
        let word = match (base_w, extra_w) {
            (Some(a), Some(b)) => bin(e, Ty::Usize, BinOp::Add, copy(a), copy(b)),
            (Some(a), None) | (None, Some(a)) => a,
            (None, None) => e.let_(Ty::Usize, Rvalue::Use(cu(0))),
        };
        Self { word, bit }
    }

    /// Overflow-free word-plus-bit address of byte offset `(row * columns + column) * elem_bytes`,
    /// avoiding 32-bit overflow in `row * columns` even when `elem_bytes` is 1 or 2 bytes and the
    /// element count exceeds `u32::MAX` (between 4 GiB and 16 GiB).
    pub(crate) fn from_2d_byte_stride(
        e: &mut Emit,
        row: Local,
        columns: Local,
        column: Local,
        elem_bytes: usize,
    ) -> Self {
        assert!(elem_bytes >= 1, "element stride must be at least 1 byte");
        if elem_bytes >= 4 {
            let row_cols = bin(e, Ty::Usize, BinOp::Mul, copy(row), copy(columns));
            let elem_idx = bin(e, Ty::Usize, BinOp::Add, copy(row_cols), copy(column));
            return Self::from_byte_stride(e, elem_idx, elem_bytes);
        }
        // `elem_bytes` is 1, 2, or 3: factor `row`, `columns`, and `column` modulo 4 first so every
        // intermediate product stays bounded by `max(word, 36) <= u32::MAX`.
        let row_q = bin(e, Ty::Usize, BinOp::Div, copy(row), cu(4));
        let row_r = bin(e, Ty::Usize, BinOp::Rem, copy(row), cu(4));
        let cols_q = bin(e, Ty::Usize, BinOp::Div, copy(columns), cu(4));
        let cols_r = bin(e, Ty::Usize, BinOp::Rem, copy(columns), cu(4));
        let col_q = bin(e, Ty::Usize, BinOp::Div, copy(column), cu(4));
        let col_r = bin(e, Ty::Usize, BinOp::Rem, copy(column), cu(4));

        let qq = bin(e, Ty::Usize, BinOp::Mul, copy(row_q), copy(cols_q));
        let q0 = bin(e, Ty::Usize, BinOp::Mul, copy(qq), cu(4));
        let q1 = bin(e, Ty::Usize, BinOp::Mul, copy(row_q), copy(cols_r));
        let q2 = bin(e, Ty::Usize, BinOp::Mul, copy(row_r), copy(cols_q));
        let q01 = bin(e, Ty::Usize, BinOp::Add, copy(q0), copy(q1));
        let q012 = bin(e, Ty::Usize, BinOp::Add, copy(q01), copy(q2));
        let q = bin(e, Ty::Usize, BinOp::Add, copy(q012), copy(col_q));

        let rr = bin(e, Ty::Usize, BinOp::Mul, copy(row_r), copy(cols_r));
        let r = bin(e, Ty::Usize, BinOp::Add, copy(rr), copy(col_r));

        let q_eb = if elem_bytes == 1 {
            q
        } else {
            bin(e, Ty::Usize, BinOp::Mul, copy(q), cu(elem_bytes))
        };
        let r_eb = if elem_bytes == 1 {
            r
        } else {
            bin(e, Ty::Usize, BinOp::Mul, copy(r), cu(elem_bytes))
        };
        let r_w = bin(e, Ty::Usize, BinOp::Div, copy(r_eb), cu(4));
        let word = bin(e, Ty::Usize, BinOp::Add, copy(q_eb), copy(r_w));
        let rem_b = bin(e, Ty::Usize, BinOp::Rem, copy(r_eb), cu(4));
        let bit = bin(e, Ty::Usize, BinOp::Mul, copy(rem_b), cu(8));
        Self {
            word,
            bit: Some(bit),
        }
    }
}

/// Overflow-free word offset and optional byte remainder for `index * stride_bytes`: the second
/// tuple element is `None` when `stride_bytes` is a multiple of 4, else a `Ty::Usize` in `0..4`.
pub(crate) fn emit_byte_stride_words(
    e: &mut Emit,
    index: Local,
    stride_bytes: usize,
) -> (Local, Option<Local>) {
    let words_per = stride_bytes / 4;
    let rem_bytes = stride_bytes % 4;
    let base_w = match words_per {
        0 => None,
        1 => Some(index),
        w => Some(bin(e, Ty::Usize, BinOp::Mul, copy(index), cu(w))),
    };
    let (extra_w, byte_rem) = match rem_bytes {
        0 => (None, None),
        1 => {
            let w = bin(e, Ty::Usize, BinOp::Div, copy(index), cu(4));
            let r = bin(e, Ty::Usize, BinOp::Rem, copy(index), cu(4));
            (Some(w), Some(r))
        }
        2 => {
            let w = bin(e, Ty::Usize, BinOp::Div, copy(index), cu(2));
            let r = bin(e, Ty::Usize, BinOp::Rem, copy(index), cu(2));
            let b = bin(e, Ty::Usize, BinOp::Mul, copy(r), cu(2));
            (Some(w), Some(b))
        }
        3 => {
            let q4 = bin(e, Ty::Usize, BinOp::Div, copy(index), cu(4));
            let q4_3 = bin(e, Ty::Usize, BinOp::Mul, copy(q4), cu(3));
            let r4 = bin(e, Ty::Usize, BinOp::Rem, copy(index), cu(4));
            let r4_3 = bin(e, Ty::Usize, BinOp::Mul, copy(r4), cu(3));
            let r_w = bin(e, Ty::Usize, BinOp::Div, copy(r4_3), cu(4));
            let w = bin(e, Ty::Usize, BinOp::Add, copy(q4_3), copy(r_w));
            let rem = bin(e, Ty::Usize, BinOp::Rem, copy(r4_3), cu(4));
            (Some(w), Some(rem))
        }
        _ => unreachable!(),
    };
    let word = match (base_w, extra_w) {
        (Some(a), Some(b)) => bin(e, Ty::Usize, BinOp::Add, copy(a), copy(b)),
        (Some(a), None) | (None, Some(a)) => a,
        (None, None) => e.let_(Ty::Usize, Rvalue::Use(cu(0))),
    };
    (word, byte_rem)
}

fn mask_bits(e: &mut Emit, value: Local, width: u32) -> Local {
    if width == 32 {
        value
    } else {
        bin(
            e,
            Ty::U32,
            BinOp::BitAnd,
            copy(value),
            c32((1u32 << width) - 1),
        )
    }
}

/// `words[addr..addr+width]` as an unsigned integer (`width` between 1 and 32 inclusive): up to two `u32`
/// word loads, a double shift and a mask, exact whether or not the field crosses a word boundary.
/// `words` is a `&[u32]` slice (one zero guard word past the last real word, D9), `addr` a word-plus-bit
/// address from the start of `words` and `width` a compile-time constant (the field's own
/// [`poot_quant::Piece::width`]).
///
/// No branch and no shift by 32 (undefined for a 32-bit operand): the high word's shift amount is
/// reduced mod 32 first, and its contribution is masked to zero, not skipped, whenever the field
/// does not reach it (`bit_in_word <= 32 - width`), via a zero/one integer selector rather than a
/// runtime branch (this decode has no control flow other than the caller's one dispatch guard).
pub(crate) fn emit_read_bits(e: &mut Emit, words: Local, addr: BitAddr, width: u32) -> Local {
    assert!((1..=32).contains(&width), "emit_read_bits: width {width}");
    let bit = addr.bit_or_zero(e);
    let word_off = bin(e, Ty::Usize, BinOp::Div, copy(bit), cu(32));
    let word_idx = bin(e, Ty::Usize, BinOp::Add, copy(addr.word), copy(word_off));
    let bit_in_word = bin(e, Ty::Usize, BinOp::Rem, copy(bit), cu(32));
    let word_idx2 = bin(e, Ty::Usize, BinOp::Add, copy(word_idx), cu(1));

    let lo = e.let_(Ty::U32, Rvalue::Use(Operand::Copy(elem(words, word_idx))));
    let hi = e.let_(Ty::U32, Rvalue::Use(Operand::Copy(elem(words, word_idx2))));

    let shift = e.let_(
        Ty::U32,
        Rvalue::Cast {
            to: Ty::U32,
            operand: copy(bit_in_word),
        },
    );
    let lo_shifted = bin(e, Ty::U32, BinOp::Shr, copy(lo), copy(shift));

    // inv_shift = (32 - bit_in_word) % 32: always a valid (0..=31) shift amount, including when
    // bit_in_word == 0 (where the raw 32 - 0 = 32 would be an undefined shift).
    let inv_raw = bin(e, Ty::Usize, BinOp::Sub, cu(32), copy(bit_in_word));
    let inv_shift = bin(e, Ty::Usize, BinOp::Rem, copy(inv_raw), cu(32));
    let inv_shift_u32 = e.let_(
        Ty::U32,
        Rvalue::Cast {
            to: Ty::U32,
            operand: copy(inv_shift),
        },
    );
    let hi_shifted = bin(e, Ty::U32, BinOp::Shl, copy(hi), copy(inv_shift_u32));

    // keep_hi = bit_in_word > (32 - width): the field actually reaches the high word. `threshold`
    // is a generation-time constant (width is fixed per call), so this is the only runtime
    // comparison, not a per-width branch table.
    let threshold = 32usize - width as usize;
    let keep_hi = bin(e, Ty::Bool, BinOp::Gt, copy(bit_in_word), cu(threshold));
    let keep_hi_u32 = e.let_(
        Ty::U32,
        Rvalue::Cast {
            to: Ty::U32,
            operand: copy(keep_hi),
        },
    );
    let hi_contrib = bin(e, Ty::U32, BinOp::Mul, copy(hi_shifted), copy(keep_hi_u32));

    let combined = bin(e, Ty::U32, BinOp::BitOr, copy(lo_shifted), copy(hi_contrib));
    mask_bits(e, combined, width)
}

/// `words[addr..addr+width]` for a field the emitter proved never straddles a word (`bit % 32 + width <= 32`, which
/// `addr` aligned to at least `width` bits guarantees): one word load, a shift and a mask. No second load, no
/// comparison, no multiply-select, unlike [`emit_read_bits`].
pub(crate) fn emit_read_narrow(e: &mut Emit, words: Local, addr: BitAddr, width: u32) -> Local {
    assert!((1..=32).contains(&width), "emit_read_narrow: width {width}");
    let bit = addr.bit_or_zero(e);
    let word_off = bin(e, Ty::Usize, BinOp::Div, copy(bit), cu(32));
    let word_idx = bin(e, Ty::Usize, BinOp::Add, copy(addr.word), copy(word_off));
    let bit_in_word = bin(e, Ty::Usize, BinOp::Rem, copy(bit), cu(32));
    let word = e.let_(Ty::U32, Rvalue::Use(Operand::Copy(elem(words, word_idx))));
    let shift = e.let_(
        Ty::U32,
        Rvalue::Cast {
            to: Ty::U32,
            operand: copy(bit_in_word),
        },
    );
    let shifted = bin(e, Ty::U32, BinOp::Shr, copy(word), copy(shift));
    mask_bits(e, shifted, width)
}

/// The `span_bits` bits of `words` starting at `addr`, as `span_bits.div_ceil(32)` consecutive 32-bit windows:
/// window `c` holds bits `addr + 32 * c ..` as a `u32`, and bits at or past `addr + span_bits` are unspecified.
/// This is the read a run of neighbouring fields shares.
///
/// The emitter proved two facts about `addr` ([`crate::packed::PieceAlignment`]): the word it starts in,
/// `addr.word + bit / 32`, is a multiple of `word_align_bits / 32` words (a power of two, at most
/// [`poot_kernel_ir::BUFFER_PARAM_ALIGN`] bytes), and `bit % 32 <= max_residue`. The read is exactly the words
/// `[first, first + (bit % 32 + span_bits).div_ceil(32))` the span can touch, which is at most
/// `(max_residue + span_bits).div_ceil(32)` words: in `u32x4` loads where the word index is 4-aligned and four words
/// remain, `u32x2` loads where it is 2-aligned and two remain, scalar loads for the rest. When `max_residue` is
/// zero the windows are the words. Otherwise one funnel shift per window, `(lo >> sh) | (hi << (32 - sh))` with the
/// left shift split in two (`(hi << 1) << (31 - sh)`) so `sh == 0` never shifts by 32; a window whose high word the
/// span cannot reach is the low word shifted alone. No word past the span's last bit is read and nothing is clamped.
pub(crate) fn emit_read_run(
    e: &mut Emit,
    words: Local,
    addr: BitAddr,
    span_bits: usize,
    word_align_bits: u32,
    max_residue: u32,
) -> Vec<Local> {
    assert!(span_bits >= 1, "emit_read_run: empty span");
    assert!(
        word_align_bits.is_power_of_two()
            && (32..=poot_kernel_ir::BUFFER_PARAM_ALIGN as u32 * 8).contains(&word_align_bits)
            && max_residue < 32,
        "emit_read_run: word alignment {word_align_bits} bits, residue {max_residue}"
    );
    let chunks = span_bits.div_ceil(32);
    let bit = addr.bit_or_zero(e);
    let touched = (max_residue as usize + span_bits).div_ceil(32);
    let word_off = bin(e, Ty::Usize, BinOp::Div, copy(bit), cu(32));
    let first = bin(e, Ty::Usize, BinOp::Add, copy(addr.word), copy(word_off));
    let loaded = emit_aligned_words(e, words, first, touched, word_align_bits);
    if max_residue == 0 {
        return loaded;
    }
    let bit_in_word = bin(e, Ty::Usize, BinOp::Rem, copy(bit), cu(32));
    let shift = e.let_(
        Ty::U32,
        Rvalue::Cast {
            to: Ty::U32,
            operand: copy(bit_in_word),
        },
    );
    let complement = bin(e, Ty::U32, BinOp::Sub, c32(31), copy(shift));
    (0..chunks)
        .map(|c| {
            let low = bin(e, Ty::U32, BinOp::Shr, copy(loaded[c]), copy(shift));
            let Some(&next) = loaded.get(c + 1) else {
                return low;
            };
            let once = bin(e, Ty::U32, BinOp::Shl, copy(next), c32(1));
            let high = bin(e, Ty::U32, BinOp::Shl, copy(once), copy(complement));
            bin(e, Ty::U32, BinOp::BitOr, copy(low), copy(high))
        })
        .collect()
}

/// `chunks` words of `words` from word `first`, a multiple of `align_bits / 32` words: the widest vector load the
/// alignment proves for each group the remaining words fill.
fn emit_aligned_words(
    e: &mut Emit,
    words: Local,
    first: Local,
    chunks: usize,
    align_bits: u32,
) -> Vec<Local> {
    let mut windows = Vec::with_capacity(chunks);
    while windows.len() < chunks {
        let at = windows.len();
        let left = chunks - at;
        let lanes = [4usize, 2, 1]
            .into_iter()
            .find(|&lanes| left >= lanes && align_bits as usize >= lanes * 32)
            .expect("one word always fits");
        let index = if at == 0 {
            first
        } else {
            bin(e, Ty::Usize, BinOp::Add, copy(first), cu(at))
        };
        if lanes == 1 {
            windows.push(e.let_(Ty::U32, Rvalue::Use(Operand::Copy(elem(words, index)))));
            continue;
        }
        let group = e.let_(
            Ty::Vec {
                elem: Box::new(Ty::U32),
                lanes: lanes as u32,
            },
            Rvalue::VectorLoad {
                place: elem(words, index),
                align_bytes: lanes as u32 * 4,
            },
        );
        for lane in 0..lanes as u32 {
            windows.push(e.let_(
                Ty::U32,
                Rvalue::VectorExtract {
                    vector: copy(group),
                    lane,
                },
            ));
        }
    }
    windows
}

#[cfg(test)]
mod tests {
    use poot_kernel_ir::interp::{Buffer, run};
    use poot_kernel_ir::test_support::workgroups_covering;
    use poot_kernel_ir::{BasicBlock, Body, Terminator};

    use super::*;
    use crate::helpers::{ld, local, slice_dtype, slice_f32};

    /// Build a one-thread body that reads `width` bits at a fixed `bit` offset out of `words` and
    /// stores the raw bits, bitcast to `f32` (the interpreter's `Buffer` has no `u32` readback), into
    /// a one-element `out`. The test recovers the exact bits via `f32::to_bits`.
    fn read_bits_body(bit: usize, width: u32) -> Body {
        let mut al = Alloc::new(vec![
            ld(Ty::Unit, false),
            ld(slice_dtype(Ty::U32, false), false),
            ld(slice_f32(true), true),
        ]);
        let (words, out) = (local(1), local(2));
        let mut emit = Emit::new(&mut al);
        let word_local = emit.let_(Ty::Usize, Rvalue::Use(cu(bit / 32)));
        let bit_local = emit.let_(Ty::Usize, Rvalue::Use(cu(bit % 32)));
        let addr = BitAddr {
            word: word_local,
            bit: Some(bit_local),
        };
        let result = emit_read_bits(&mut emit, words, addr, width);
        let bits_f32 = emit.let_(
            Ty::F32,
            Rvalue::Bitcast {
                to: Ty::F32,
                operand: copy(result),
            },
        );
        let zero = emit.let_(Ty::Usize, Rvalue::Use(cu(0)));
        emit.assign(elem(out, zero), Rvalue::Use(copy(bits_f32)));
        let block = BasicBlock {
            statements: emit.take(),
            terminator: Terminator::Return,
        };
        Body::new("read_bits_probe", 2, al.locals, vec![block])
    }

    fn read_at(words: &[u32], bit: usize, width: u32) -> u32 {
        let body = read_bits_body(bit, width);
        let mut buffers = [Buffer::from_u32s(words), Buffer::from_f32s(&[0.0])];
        run(&body, workgroups_covering(&body, 1), &mut buffers).unwrap();
        buffers[1].to_f32s().unwrap()[0].to_bits()
    }

    #[test]
    fn reads_within_one_word() {
        let words = [0b1010_1100_u32, 0, 0];
        assert_eq!(read_at(&words, 0, 4), 0b1100);
        assert_eq!(read_at(&words, 4, 4), 0b1010);
        assert_eq!(read_at(&words, 0, 8), 0b1010_1100);
    }

    #[test]
    fn reads_spanning_a_word_boundary() {
        // low word's top 4 bits are 0b1101, high word's low 4 bits are 0b0110: a 8-bit field
        // starting at bit 28 must read 0b0110_1101.
        let words = [0b1101u32 << 28, 0b0110u32, 0];
        assert_eq!(read_at(&words, 28, 8), 0b0110_1101);
    }

    #[test]
    fn reads_a_full_word_at_a_word_boundary() {
        let words = [0xdead_beefu32, 0x1234_5678, 0];
        assert_eq!(read_at(&words, 0, 32), 0xdead_beef);
        assert_eq!(read_at(&words, 32, 32), 0x1234_5678);
    }

    #[test]
    fn reads_the_last_bit_of_a_word_without_touching_the_guard() {
        // width 1 at bit 31: entirely inside the low word (no overflow), so the guard word (all
        // zero here) must contribute nothing.
        let words = [0x8000_0000u32, 0];
        assert_eq!(read_at(&words, 31, 1), 1);
    }

    /// A one-thread body that stores the windows of [`emit_read_run`] over `span` bits at bit `bit` of `words`, whose
    /// start the emitter proves word-aligned to `word_align` bits with at most `residue` bits in its word, bitcast to
    /// `f32` (the interpreter has no `u32` readback), into `out[0..windows]`.
    fn windows_body(bit: usize, span: usize, word_align: u32, residue: u32) -> Body {
        let mut al = Alloc::new(vec![
            ld(Ty::Unit, false),
            ld(slice_dtype(Ty::U32, false), false),
            ld(slice_f32(true), true),
        ]);
        let (words, out) = (local(1), local(2));
        let mut emit = Emit::new(&mut al);
        let word_local = emit.let_(Ty::Usize, Rvalue::Use(cu(bit / 32)));
        let bit_local = emit.let_(Ty::Usize, Rvalue::Use(cu(bit % 32)));
        let addr = BitAddr {
            word: word_local,
            bit: Some(bit_local),
        };
        let windows = emit_read_run(&mut emit, words, addr, span, word_align, residue);
        for (c, window) in windows.into_iter().enumerate() {
            let as_f32 = emit.let_(
                Ty::F32,
                Rvalue::Bitcast {
                    to: Ty::F32,
                    operand: copy(window),
                },
            );
            let at = emit.let_(Ty::Usize, Rvalue::Use(cu(c)));
            emit.assign(elem(out, at), Rvalue::Use(copy(as_f32)));
        }
        let block = BasicBlock {
            statements: emit.take(),
            terminator: Terminator::Return,
        };
        Body::new("read_windows_probe", 2, al.locals, vec![block])
    }

    fn windows_at(
        words: &[u32],
        bit: usize,
        span: usize,
        word_align: u32,
        residue: u32,
    ) -> Result<Vec<u32>, poot_kernel_ir::interp::InterpError> {
        let body = windows_body(bit, span, word_align, residue);
        let mut buffers = [
            Buffer::from_u32s(words),
            Buffer::from_f32s(&vec![0.0; span.div_ceil(32)]),
        ];
        run(&body, workgroups_covering(&body, 1), &mut buffers)?;
        Ok(buffers[1]
            .to_f32s()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect())
    }

    /// Bits `at .. at + 32` of `words` read one bit at a time, zero past the last word.
    fn scalar_window(words: &[u32], at: usize) -> u32 {
        (0..32).fold(0u32, |acc, k| {
            let bit = at + k;
            let set = words
                .get(bit / 32)
                .is_some_and(|word| word >> (bit % 32) & 1 == 1);
            acc | u32::from(set) << k
        })
    }

    /// The widest alignment in bits, from 32 to 128, that the word `bit` starts in is a multiple of.
    fn word_alignment_of(bit: usize) -> u32 {
        1 << ((bit - bit % 32) | 128).trailing_zeros().min(7)
    }

    /// Every window over every span of 1 to 160 bits at every start bit of the data words (the last word is the
    /// zero guard), read at the word alignment the start's word has and the residue it has: the widest vector
    /// load, plain words, or the funnel (`bit % 32 == 0` with a residue bound, where the shift is 0 and `hi << 32`
    /// would be undefined unless split; the last data bit). Only the bits of the span are compared: the rest of
    /// the last window is unspecified.
    /// Mutation: `31 - shift` -> `30 - shift` in `emit_read_run`; every start bit but a word's first goes red.
    #[test]
    fn windows_equal_the_scalar_read_at_every_start_bit() {
        let words = [
            0xdead_beef_u32,
            0x1234_5678,
            0x8000_0001,
            0xffff_0000,
            0x0f0f_a5a5,
            0x7777_1111,
            0xcafe_f00d,
            0x0123_4567,
            0x89ab_cdef,
            0x1357_9bdf,
            0,
        ];
        for span in (1..=160).step_by(7).chain([32, 64, 96, 128, 160]) {
            for bit in 0..(words.len() - 1) * 32 {
                let residue = (bit % 32) as u32;
                // The words the span touches, all inside the slice: the data and its zero guard.
                if bit / 32 + (bit % 32 + span).div_ceil(32) > words.len() {
                    continue;
                }
                let align = word_alignment_of(bit);
                let got = windows_at(&words, bit, span, align, residue).unwrap();
                assert_eq!(got.len(), span.div_ceil(32));
                for (c, window) in got.into_iter().enumerate() {
                    let used = (span - 32 * c).min(32);
                    let mask = if used == 32 {
                        u32::MAX
                    } else {
                        (1 << used) - 1
                    };
                    assert_eq!(
                        window & mask,
                        scalar_window(&words, bit + 32 * c) & mask,
                        "bit {bit} (word align {align}), span {span}, window {c}"
                    );
                }
            }
        }
    }

    /// An aligned run reads exactly the words of its span: no word past it, whatever the vector split, so the last
    /// word of the data needs no guard. Mutation: read one word more than `touched` in `emit_read_run`; the
    /// buffer ends and the interpreter faults.
    #[test]
    fn an_aligned_run_reads_only_its_words() {
        let words = [
            0xdead_beef_u32,
            0x1234_5678,
            0x8000_0001,
            0xffff_0000,
            0x0f0f_a5a5,
        ];
        for count in 1..=5 {
            let got = windows_at(&words[..count], 0, count * 32, 128, 0).unwrap();
            assert_eq!(
                got,
                words[..count],
                "{count} word(s) of a {count}-word buffer"
            );
        }
    }

    /// A run declared more aligned than its start is a wrong proof: the interpreter refuses the vector load.
    #[test]
    fn a_run_declared_more_aligned_than_its_start_is_refused() {
        let words = [1u32, 2, 3, 4, 5, 6, 7, 8, 0];
        let refused = windows_at(&words, 32, 128, 128, 0).unwrap_err();
        assert!(
            matches!(
                refused,
                poot_kernel_ir::interp::InterpError::Fault {
                    fault: poot_kernel_ir::interp::Fault::MisalignedVectorLoad { .. },
                    ..
                }
            ),
            "{refused:?}"
        );
    }

    /// Evaluate a straight-line sequence of `Ty::Usize` / `Ty::U32` statements strictly in checked 32-bit
    /// unsigned arithmetic (`SpirvVulkan`'s `OpTypeInt 32 0` lowering of `Ty::Usize`), panicking on any
    /// intermediate `u32` wrap-around.
    fn eval_checked_u32(
        statements: &[poot_kernel_ir::Statement],
        preset: &[(Local, u32)],
    ) -> std::collections::HashMap<Local, u32> {
        use poot_kernel_ir::Statement;
        let mut env: std::collections::HashMap<Local, u32> = preset.iter().copied().collect();
        let val = |op: &Operand, env: &std::collections::HashMap<Local, u32>| -> u32 {
            match op {
                Operand::Const(Constant::Usize(v)) => {
                    u32::try_from(*v).expect("32-bit usize constant fits u32")
                }
                Operand::Const(Constant::U32(v)) => *v,
                Operand::Copy(place) | Operand::Move(place) => {
                    assert!(place.projection.is_empty());
                    env[&place.local]
                }
                other => panic!("unexpected operand in address chain: {other:?}"),
            }
        };
        for stmt in statements {
            let Statement::Assign(place, rvalue) = stmt else {
                panic!("unexpected statement in address chain: {stmt:?}");
            };
            assert!(place.projection.is_empty());
            let out = match rvalue {
                Rvalue::Use(op) => val(op, &env),
                Rvalue::BinaryOp(op, lhs, rhs) => {
                    let (a, b) = (val(lhs, &env), val(rhs, &env));
                    match op {
                        BinOp::Add => a
                            .checked_add(b)
                            .unwrap_or_else(|| panic!("u32 Add overflow: {a} + {b}")),
                        BinOp::Mul => a
                            .checked_mul(b)
                            .unwrap_or_else(|| panic!("u32 Mul overflow: {a} * {b}")),
                        BinOp::Div => a / b,
                        BinOp::Rem => a % b,
                        other => panic!("unexpected binary op in address chain: {other:?}"),
                    }
                }
                other => panic!("unexpected rvalue in address chain: {other:?}"),
            };
            env.insert(place.local, out);
        }
        env
    }

    /// Word-plus-bit addressing (`BitAddr::from_byte_stride`, `BitAddr::from_2d_byte_stride`, and
    /// `emit_byte_stride_words`) never overflows 32-bit `usize` arithmetic (`SpirvVulkan`) at any intermediate
    /// step up to `u32::MAX - 1` words (~16 GiB), including `Qwen4-35B-A3B`'s `[248_320, 2048]` `Q8_0`
    /// `output.weight` (515.31 MiB, `4.323e9` bits > `u32::MAX`), every `stride_bytes % 4` residue `{0, 1, 2, 3}`,
    /// every GGUF block byte width, and 1/2/3/4-byte 2-D planar matrices between 4 GiB and 16 GiB.
    #[test]
    fn word_plus_bit_addressing_never_overflows_u32_up_to_16_gib() {
        // 1. Qwen4-35B-A3B `output.weight`: `[248_320, 2048]` Q8_0 (`stride_bytes = 34`, 64 blocks/row).
        // Row 246_723 straddles 2^32 bits; row 246_724 and last row 248_319 are past 2^32 bits.
        for block_idx in [
            0u32,
            1,
            246_723 * 64 + 48,
            246_723 * 64 + 49,
            246_724 * 64,
            248_320 * 64 - 1,
        ] {
            let mut al = Alloc::new(vec![ld(Ty::Unit, false), ld(Ty::Usize, false)]);
            let idx_local = local(1);
            let mut emit = Emit::new(&mut al);
            let addr = BitAddr::from_byte_stride(&mut emit, idx_local, 34);
            let stmts = emit.take();
            let env = eval_checked_u32(&stmts, &[(idx_local, block_idx)]);
            let got_word = env[&addr.word] as u128;
            let got_bit = addr.bit.map_or(0, |l| env[&l] as u128);
            let exact_bits = block_idx as u128 * 34 * 8;
            assert_eq!(got_word, exact_bits / 32);
            assert_eq!(got_bit, exact_bits % 32);
        }

        // 2. Every `stride_bytes % 4` residue `{0, 1, 2, 3}` and every GGUF block byte stride right up to the
        // 16 GiB ceiling (`max_data_words = u32::MAX - 1`, leaving one guard word at `u32::MAX - 1`).
        let max_data_bytes = (u32::MAX as u64 - 1) * 4;
        for stride_bytes in [
            1usize, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 22, 24, 34, 50, 54, 56, 66, 68, 82, 84,
            110, 136, 144, 176, 210,
        ] {
            let max_idx =
                u32::try_from(max_data_bytes / stride_bytes as u64 - 1).unwrap_or(u32::MAX - 1);
            for idx in [
                0,
                1,
                2,
                3,
                4,
                max_idx.saturating_sub(3),
                max_idx.saturating_sub(2),
                max_idx.saturating_sub(1),
                max_idx,
            ] {
                let mut al = Alloc::new(vec![ld(Ty::Unit, false), ld(Ty::Usize, false)]);
                let idx_local = local(1);
                let mut emit = Emit::new(&mut al);
                let addr = BitAddr::from_byte_stride(&mut emit, idx_local, stride_bytes);
                let (word_only, byte_rem) =
                    emit_byte_stride_words(&mut emit, idx_local, stride_bytes);
                let stmts = emit.take();
                let env = eval_checked_u32(&stmts, &[(idx_local, idx)]);
                let got_word = env[&addr.word] as u128;
                let got_bit = addr.bit.map_or(0, |l| env[&l] as u128);
                let exact_bytes = idx as u128 * stride_bytes as u128;
                assert_eq!(
                    (got_word, got_bit),
                    (exact_bytes / 4, (exact_bytes % 4) * 8),
                    "stride_bytes={stride_bytes} idx={idx}"
                );
                let got_word_only = env[&word_only] as u128;
                let got_byte_rem = byte_rem.map_or(0, |l| env[&l] as u128);
                assert_eq!(
                    (got_word_only, got_byte_rem),
                    (exact_bytes / 4, exact_bytes % 4),
                    "emit_byte_stride_words stride_bytes={stride_bytes} idx={idx}"
                );
            }
        }

        // 3. 2-D planar element addressing (`from_2d_byte_stride`) across 1-, 2-, 3-, and 4-byte elements for
        // shapes past 4 GiB (where naive `row * columns` overflows `u32`) up to ~15.5 GiB, including non-multiple-of-4
        // column counts.
        let shapes = [
            (1usize, 2_000_000u32, 8192u32), // 16.38 GB E4M3 codes (> 2^32 elements)
            (1, 1_900_003, 8193),            // 15.57 GB odd columns (rem 1)
            (1, 1_900_002, 8194),            // 15.57 GB even non-4 columns (rem 2)
            (1, 1_900_001, 8195),            // 15.57 GB rem-3 columns
            (2, 1_000_000, 8193),            // 16.38 GB BF16/F16 scales (> 2^32 elements)
            (3, 650_000, 8195),              // 15.98 GB 3-byte stride
            (4, 500_000, 8193),              // 16.38 GB F32 scales
        ];
        for (elem_bytes, rows, cols) in shapes {
            for (r, c) in [
                (0, 0),
                (0, cols - 1),
                (rows - 1, 0),
                (rows - 1, cols - 1),
                (rows - 2, cols - 3),
            ] {
                let mut al = Alloc::new(vec![
                    ld(Ty::Unit, false),
                    ld(Ty::Usize, false),
                    ld(Ty::Usize, false),
                    ld(Ty::Usize, false),
                ]);
                let (row_l, cols_l, col_l) = (local(1), local(2), local(3));
                let mut emit = Emit::new(&mut al);
                let addr =
                    BitAddr::from_2d_byte_stride(&mut emit, row_l, cols_l, col_l, elem_bytes);
                let stmts = emit.take();
                let env = eval_checked_u32(&stmts, &[(row_l, r), (cols_l, cols), (col_l, c)]);
                let got_word = env[&addr.word] as u128;
                let got_bit = addr.bit.map_or(0, |l| env[&l] as u128);
                let exact_bytes = (r as u128 * cols as u128 + c as u128) * elem_bytes as u128;
                assert_eq!(
                    (got_word, got_bit),
                    (exact_bytes / 4, (exact_bytes % 4) * 8),
                    "2D elem_bytes={elem_bytes} [{rows}, {cols}] at ({r}, {c})"
                );
            }
        }
    }
}
