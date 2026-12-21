//! The attention op attributes and their typing rule.

use super::{
    DType, DTypeClass, DTypeClassExt, NonZeroUsize, OperandPrecision, ShapeError, TensorType,
    arity, reject_quantized_activation,
};

/// The parameters of [`OpKind::Attention`](crate::OpKind::Attention): the one attention family, whatever its phase.
///
/// `mask`, `key` and `bound` name the operand conventions the kernels read. A variant added to one is a new case
/// every consumer matches, never a flag on the others. The operand list is `[q, k, v, mask]`, then the shared key
/// part when `key` is [`KeyLayout::Split`] or the block table `read` when it is [`KeyLayout::Paged`], then `len`
/// when `bound` is [`KvBound::Live`], then the per-head `sinks [Hq]` when `sink` is [`SinkOperand::PerHead`].
#[derive(Clone, Debug)]
pub struct AttentionAttrs {
    /// Query heads per key/value head (`Hq / Hkv`).
    pub n_rep: usize,
    /// Multiplier on the `Q K^T` scores.
    pub scale: f32,
    /// `Some(c)` applies `c * tanh(scores / c)` (Gemma2/Grok logit softcapping, [`crate::ops::softcap`]) to the
    /// scaled scores before the mask is added; `None` applies none.
    pub softcap: Option<f32>,
    /// How the mask operand enters the scores.
    pub mask: MaskOperand,
    /// How the key operand is laid out.
    pub key: KeyLayout,
    /// Which keys the kernel visits.
    pub bound: KvBound,
    /// Whether the softmax carries a learned per-head sink logit.
    pub sink: SinkOperand,
    /// How Q, K, V and the probabilities P enter the two products: P is rounded where it enters `P V`.
    pub precision: OperandPrecision,
}

/// Equality is structural: the float fields compare by bit pattern, so equal attributes hash equal and a NaN scale
/// equals itself.
impl PartialEq for AttentionAttrs {
    fn eq(&self, other: &Self) -> bool {
        self.n_rep == other.n_rep
            && self.scale.to_bits() == other.scale.to_bits()
            && self.softcap.map(f32::to_bits) == other.softcap.map(f32::to_bits)
            && self.mask == other.mask
            && self.key == other.key
            && self.bound == other.bound
            && self.sink == other.sink
            && self.precision == other.precision
    }
}

impl Eq for AttentionAttrs {}

impl std::hash::Hash for AttentionAttrs {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.n_rep.hash(state);
        self.scale.to_bits().hash(state);
        self.softcap.map(f32::to_bits).hash(state);
        self.mask.hash(state);
        self.key.hash(state);
        self.bound.hash(state);
        self.sink.hash(state);
        self.precision.hash(state);
    }
}

impl AttentionAttrs {
    /// Attention over a dense key tensor, an additive mask operand and every key position (the form the
    /// matcher emits).
    pub fn new(n_rep: usize, scale: f32, softcap: Option<f32>) -> Self {
        Self {
            n_rep,
            scale,
            softcap,
            mask: MaskOperand::Additive,
            key: KeyLayout::Single,
            bound: KvBound::Capacity,
            sink: SinkOperand::Absent,
            precision: OperandPrecision::Exact,
        }
    }

    /// Operand index of the per-head sink logits when [`Self::sink`] is [`SinkOperand::PerHead`].
    pub const fn sink_operand_index(&self) -> Option<usize> {
        match self.sink {
            SinkOperand::Absent => None,
            SinkOperand::PerHead => {
                let extra_key =
                    matches!(self.key, KeyLayout::Split { .. } | KeyLayout::Paged { .. }) as usize;
                let live = matches!(self.bound, KvBound::Live) as usize;
                Some(4 + extra_key + live)
            }
        }
    }
}

/// Whether [`AttentionAttrs`]'s softmax includes a sink: one position-independent logit per query head that
/// takes part in the row maximum and the normalizer but is no key, so it adds nothing to the weighted value
/// sum (gpt-oss, DeepSeek-V4). Equivalent to a sink column concatenated to the scores with a zero value row.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum SinkOperand {
    /// No sink: the softmax runs over the keys alone.
    Absent,
    /// A `[Hq]` operand, the last of the operand list, holds the sink logit of each query head, in the
    /// query's dtype.
    PerHead,
}

/// How [`AttentionAttrs`]'s mask operand enters the scores.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum MaskOperand {
    /// A `[B,Hm,Lq,Lk]` tensor added to the scaled (and softcapped) scores.
    Additive,
    /// The causal mask of absolute positions, stated rather than materialized: the operand is the I32
    /// `[B,Lq]` position of each query row, and key `j` is visible to query `(b, i)` when `j <= pos[b,i]`
    /// and, under a window, `pos[b,i] - j < window`. A hidden key adds nothing to the softmax, so a kernel
    /// visits only the keys between the window's start and the position instead of reading a mask element
    /// per key. The decomposition is `ops::causal_mask_from_pos` over a key axis of `Lk`. A row whose
    /// position is negative (a padded query) sees no key there and key 0 in a kernel; its output is dropped
    /// by its caller either way.
    Causal {
        /// The most recent keys a query sees (`pos - j < window`); `None` is every earlier key. At least 1.
        window: Option<usize>,
    },
}

/// How [`AttentionAttrs`]'s key operand is laid out.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum KeyLayout {
    /// One dense `[B,Hkv,Lk,D]` tensor.
    Single,
    /// The key is two operands concatenated on the head axis: `k_head [B,Hkv,Lk,D - shared_dim]` and
    /// `k_shared [B,1,Lk,shared_dim]`, the latter broadcast over every key head (MLA's `k_nope` and the
    /// rotary `k_pe`). The shared operand follows `mask` in the operand list.
    Split {
        /// The width `s` of the shared operand's last axis; the head part is `D - s` wide.
        shared_dim: usize,
    },
    /// The key and the value are read in place from the paged KV pools they live in: `k [S,Hkv,Dk]` and
    /// `v [S,Hkv,Dv]` are the pools of `S` slots grouped in blocks of `block` slots, and the I32 `table
    /// [B,Lk/block]` operand, which follows `mask` in the operand list, names the pool block holding the
    /// `block` positions of block `i` of batch row `b`: logical position `t` of row `b` is pool slot
    /// `table[b, t / block] * block + t % block`. It is the decomposition [`crate::ops::paged_view`] of each
    /// pool (a gather by the slots the table spells), without the materialized `[B,Hkv,Lk,D]` copies. `Lk`
    /// is a multiple of `block`, and every `table` word must be a block of the pool; the matcher fuses only
    /// a table whose declared range proves it.
    Paged {
        /// The positions each table entry covers, and the slots of one pool block.
        block: NonZeroUsize,
    },
}

/// Which keys [`AttentionAttrs`]'s kernel visits.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum KvBound {
    /// All `Lk` positions: the mask removes the ones that must not count.
    Capacity,
    /// The first `len[b]` positions of batch row `b`, `1 <= len[b] <= Lk`, read from an I32 `len [B]` operand
    /// that follows the key operands. Inactive keys and values are selected away before either matmul and
    /// inactive scores to `-inf` before softmax, so whatever they hold (NaN included) never reaches the output
    /// ([`crate::ops::attention_live`] is the one definition).
    Live,
}

pub(super) fn reject_i32_region(
    op: &'static str,
    output: TensorType,
) -> Result<TensorType, ShapeError> {
    if output.dtype == DType::I32 {
        Err(ShapeError::DtypeOp {
            op,
            dtype: DType::I32,
        })
    } else {
        Ok(output)
    }
}

/// The typing rule of `Attention`. Operands are `[q, k, v, mask]`, then the shared key part for a
/// [`KeyLayout::Split`] or the I32 `read [B,Lk/block]` block table of the `[S,Hkv,D]` pools `k` and `v` for a
/// [`KeyLayout::Paged`], then the I32 `len [B]` for a [`KvBound::Live`]. Every consumer (the oracle, the
/// generated kernels) indexes the operands densely, with no broadcast strides: `q[B,Hq,Lq,Dk]` with `n_rep | Hq`,
/// `k[B,Hq/n_rep,Lk,Dk]` (or `Dk - shared_dim` wide next to `k_shared[B,1,Lk,shared_dim]`), `v[B,Hq/n_rep,Lk,Dv]`
/// and `mask[B,Hm,Lq,Lk]` with `Hm` either 1 (one plane shared by every head) or `Hq` (one per head, for ALiBi).
/// The output is `[B,Hq,Lq,Dv]` in q's dtype. A K/V or mask that the decomposition would merely broadcast (a
/// size-1 head or batch axis) is not this op. `Lq` and `Lk` are independent: decode (`Lq == 1`), a first prefill
/// (`Lq == Lk`) and a prefill into a cache (`1 < Lq < Lk`) all type here, at every float dtype and either
/// bound: a live bound's decomposition selects inactive keys with a bit-moving `Select`, which every float width
/// has.
/// Whether an attention key or value stored as `stored` is read by a query of `query`: the query's own dtype,
/// or a two-byte float under an f32 query, which the attention widens to f32 on load (a narrow KV cache,
/// POOT-1395). The decomposition states the widening as a `Cast` of the operand.
pub(crate) fn stored_kv_reads_as(stored: DType, query: DType) -> bool {
    stored == query || (query == DType::F32 && matches!(stored, DType::F16 | DType::BF16))
}

pub(super) fn infer_attention(
    ins: &[TensorType],
    attrs: &AttentionAttrs,
) -> Result<TensorType, ShapeError> {
    let split = matches!(attrs.key, KeyLayout::Split { .. });
    let paged = matches!(attrs.key, KeyLayout::Paged { .. });
    let live = matches!(attrs.bound, KvBound::Live);
    let sink = matches!(attrs.sink, SinkOperand::PerHead);
    arity(
        ins,
        4 + usize::from(split || paged) + usize::from(live) + usize::from(sink),
    )?;
    reject_quantized_activation("Attention", attrs.precision)?;
    let (q, k, v, mask) = (&ins[0], &ins[1], &ins[2], &ins[3]);
    let shared = split.then(|| &ins[4]);
    let read = paged.then(|| &ins[4]);
    let len = live.then(|| &ins[ins.len() - 1 - usize::from(sink)]);
    let sinks = sink.then(|| &ins[ins.len() - 1]);
    // Float operands only: the decomposition's softmax (`Exp`, `Div`) does not type over I32.
    if q.dtype.class() != DTypeClass::Arithmetic {
        return Err(ShapeError::DtypeOp {
            op: "Attention",
            dtype: q.dtype,
        });
    }
    let additive = matches!(attrs.mask, MaskOperand::Additive);
    for (operand, t) in [("k", k), ("v", v)]
        .into_iter()
        .chain(shared.map(|t| ("k_shared", t)))
        .chain(sinks.map(|t| ("sinks", t)))
    {
        if !stored_kv_reads_as(t.dtype, q.dtype) {
            return Err(ShapeError::AttentionDtype {
                operand,
                expected: q.dtype,
                actual: t.dtype,
            });
        }
    }
    if additive && mask.dtype != q.dtype {
        return Err(ShapeError::AttentionDtype {
            operand: "mask",
            expected: q.dtype,
            actual: mask.dtype,
        });
    }
    if let Some(read) = read
        && read.dtype != DType::I32
    {
        return Err(ShapeError::AttentionDtype {
            operand: "read",
            expected: DType::I32,
            actual: read.dtype,
        });
    }
    let n_rep = attrs.n_rep;
    let &[bsz, hq, lq, dk] = q.shape.as_slice() else {
        return Err(ShapeError::AttentionQuery {
            n_rep,
            actual: q.shape.clone(),
        });
    };
    if n_rep == 0 || hq % n_rep != 0 {
        return Err(ShapeError::AttentionQuery {
            n_rep,
            actual: q.shape.clone(),
        });
    }
    let hkv = hq / n_rep;
    // The key and value extents `Lk` and `Dv`, with the key and value operands checked against them: a dense
    // `[B,Hkv,Lk,..]` pair, or one `[S,Hkv,..]` pool each read through the `[B,Lk]` slot map.
    let (lk, dv) = match (read, attrs.key) {
        (Some(read), KeyLayout::Paged { block }) => {
            let &[rows, blocks] = read.shape.as_slice() else {
                return Err(ShapeError::AttentionOperand {
                    operand: "read",
                    expected: vec![bsz, 1],
                    actual: read.shape.clone(),
                });
            };
            if rows != bsz {
                return Err(ShapeError::AttentionOperand {
                    operand: "read",
                    expected: vec![bsz, blocks],
                    actual: read.shape.clone(),
                });
            }
            let lk = blocks * block.get();
            let Some(&slots) = k.shape.first() else {
                return Err(ShapeError::AttentionOperand {
                    operand: "k",
                    expected: vec![1, hkv, dk],
                    actual: k.shape.clone(),
                });
            };
            let k_expected = [slots, hkv, dk];
            if k.shape != k_expected {
                return Err(ShapeError::AttentionOperand {
                    operand: "k",
                    expected: k_expected.to_vec(),
                    actual: k.shape.clone(),
                });
            }
            let Some(&dv) = v.shape.get(2) else {
                return Err(ShapeError::AttentionOperand {
                    operand: "v",
                    expected: vec![slots, hkv, dk],
                    actual: v.shape.clone(),
                });
            };
            let v_expected = [slots, hkv, dv];
            if dv == 0 || v.shape != v_expected {
                return Err(ShapeError::AttentionOperand {
                    operand: "v",
                    expected: v_expected.to_vec(),
                    actual: v.shape.clone(),
                });
            }
            (lk, dv)
        }
        _ => {
            let Some(&lk) = k.shape.get(2) else {
                return Err(ShapeError::AttentionOperand {
                    operand: "k",
                    expected: vec![bsz, hkv, lq, dk],
                    actual: k.shape.clone(),
                });
            };
            let key_width = match attrs.key {
                KeyLayout::Single | KeyLayout::Paged { .. } => dk,
                KeyLayout::Split { shared_dim } => {
                    if shared_dim == 0 || shared_dim >= dk {
                        return Err(ShapeError::AttentionOperand {
                            operand: "k_shared",
                            expected: vec![bsz, 1, lk, shared_dim],
                            actual: vec![bsz, 1, lk, dk],
                        });
                    }
                    dk - shared_dim
                }
            };
            let k_expected = [bsz, hkv, lk, key_width];
            if k.shape != k_expected {
                return Err(ShapeError::AttentionOperand {
                    operand: "k",
                    expected: k_expected.to_vec(),
                    actual: k.shape.clone(),
                });
            }
            if let (KeyLayout::Split { shared_dim }, Some(shared)) = (attrs.key, shared) {
                let expected = [bsz, 1, lk, shared_dim];
                if shared.shape != expected {
                    return Err(ShapeError::AttentionOperand {
                        operand: "k_shared",
                        expected: expected.to_vec(),
                        actual: shared.shape.clone(),
                    });
                }
            }
            let Some(&dv) = v.shape.get(3) else {
                return Err(ShapeError::AttentionOperand {
                    operand: "v",
                    expected: vec![bsz, hkv, lk, dk],
                    actual: v.shape.clone(),
                });
            };
            let v_expected = [bsz, hkv, lk, dv];
            if dv == 0 || v.shape != v_expected {
                return Err(ShapeError::AttentionOperand {
                    operand: "v",
                    expected: v_expected.to_vec(),
                    actual: v.shape.clone(),
                });
            }
            (lk, dv)
        }
    };
    match attrs.mask {
        MaskOperand::Additive => {
            let mask_heads = if mask.shape.get(1) == Some(&hq) {
                hq
            } else {
                1
            };
            let dense_mask = [bsz, mask_heads, lq, lk];
            if mask.shape != dense_mask {
                return Err(ShapeError::AttentionOperand {
                    operand: "mask",
                    expected: dense_mask.to_vec(),
                    actual: mask.shape.clone(),
                });
            }
        }
        MaskOperand::Causal { window } => {
            if mask.dtype != DType::I32 {
                return Err(ShapeError::AttentionDtype {
                    operand: "positions",
                    expected: DType::I32,
                    actual: mask.dtype,
                });
            }
            if mask.shape != [bsz, lq] || window == Some(0) {
                return Err(ShapeError::AttentionOperand {
                    operand: "positions",
                    expected: vec![bsz, lq],
                    actual: mask.shape.clone(),
                });
            }
        }
    }
    if let Some(len) = len
        && (len.dtype != DType::I32 || len.shape != [bsz])
    {
        return Err(ShapeError::AttentionOperand {
            operand: "len",
            expected: vec![bsz],
            actual: len.shape.clone(),
        });
    }
    if let Some(sinks) = sinks
        && sinks.shape != [hq]
    {
        return Err(ShapeError::AttentionOperand {
            operand: "sinks",
            expected: vec![hq],
            actual: sinks.shape.clone(),
        });
    }
    Ok(TensorType::new(vec![bsz, hq, lq, dv], q.dtype))
}
