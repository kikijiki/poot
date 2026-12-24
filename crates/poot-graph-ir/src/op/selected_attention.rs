//! The selected-attention attributes, layout and typing rule.

use super::{
    DType, DTypeClass, DTypeClassExt, KeyLayout, OperandPrecision, ShapeError, TensorType, arity,
    reject_quantized_activation, stored_kv_reads_as,
};

/// The attributes of [`OpKind::SelectedAttention`](crate::OpKind::SelectedAttention).
#[derive(Clone, Debug)]
pub struct SelectedAttentionAttrs {
    /// Query heads per key/value head (`Hq / Hkv`).
    pub n_rep: usize,
    /// Multiplier on the `Q K^T` scores.
    pub scale: f32,
    /// `Some(c)` applies `c * tanh(scores / c)` to the scaled scores; `None` applies none.
    pub softcap: Option<f32>,
    /// The positions each selected block covers.
    pub ratio: usize,
    /// The blocks each query reads: the width of the `ids` operand.
    pub k: usize,
    /// How the key and value operands are laid out (`Single` dense `[B, Hkv, Lk, D]` or `Paged` `[S, Hkv, D]`
    /// pools read through a trailing `[B, Lk / block]` I32 block-table operand).
    pub key: KeyLayout,
    /// How Q, K, V and the probabilities enter the two products.
    pub precision: OperandPrecision,
}

/// Equality is structural: the float fields compare by bit pattern, so equal attributes hash equal.
impl PartialEq for SelectedAttentionAttrs {
    fn eq(&self, other: &Self) -> bool {
        self.n_rep == other.n_rep
            && self.scale.to_bits() == other.scale.to_bits()
            && self.softcap.map(f32::to_bits) == other.softcap.map(f32::to_bits)
            && self.ratio == other.ratio
            && self.k == other.k
            && self.key == other.key
            && self.precision == other.precision
    }
}

impl Eq for SelectedAttentionAttrs {}

impl std::hash::Hash for SelectedAttentionAttrs {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.n_rep.hash(state);
        self.scale.to_bits().hash(state);
        self.softcap.map(f32::to_bits).hash(state);
        self.ratio.hash(state);
        self.k.hash(state);
        self.key.hash(state);
        self.precision.hash(state);
    }
}

/// The extents a [`OpKind::SelectedAttention`](crate::OpKind::SelectedAttention)'s operands fix.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct SelectedAttentionLayout {
    /// Batch rows `B`.
    pub batch: usize,
    /// Query heads `Hq`.
    pub hq: usize,
    /// Query rows per batch row `Lq`.
    pub lq: usize,
    /// Stored key positions `Lk`.
    pub lk: usize,
    /// The query and key head width.
    pub dk: usize,
    /// The value and output head width.
    pub dv: usize,
}

impl SelectedAttentionAttrs {
    /// The layout `ins` (`[q, k, v, ids, pos]`, or `[q, k_pool, v_pool, ids, pos, read]` under
    /// [`KeyLayout::Paged`]) imply, or the typing error.
    pub fn layout(&self, ins: &[TensorType]) -> Result<SelectedAttentionLayout, ShapeError> {
        let expected_arity = match self.key {
            KeyLayout::Single => 5,
            KeyLayout::Paged { .. } | KeyLayout::Split { .. } => 6,
        };
        arity(ins, expected_arity)?;
        reject_quantized_activation("SelectedAttention", self.precision)?;
        let (q, k, v, ids, pos) = (&ins[0], &ins[1], &ins[2], &ins[3], &ins[4]);
        if self.ratio == 0 || self.k == 0 {
            return Err(ShapeError::SelectedAttention {
                ratio: self.ratio,
                k: self.k,
            });
        }
        if q.dtype.class() != DTypeClass::Arithmetic {
            return Err(ShapeError::DtypeOp {
                op: "SelectedAttention",
                dtype: q.dtype,
            });
        }
        for (operand, t) in [("k", k), ("v", v)] {
            if !stored_kv_reads_as(t.dtype, q.dtype) {
                return Err(ShapeError::AttentionDtype {
                    operand,
                    expected: q.dtype,
                    actual: t.dtype,
                });
            }
        }
        for (operand, t) in [("ids", ids), ("pos", pos)] {
            if t.dtype != DType::I32 {
                return Err(ShapeError::AttentionDtype {
                    operand,
                    expected: DType::I32,
                    actual: t.dtype,
                });
            }
        }
        let n_rep = self.n_rep;
        let &[batch, hq, lq, dk] = q.shape.as_slice() else {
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
        let (lk, dv) = match self.key {
            KeyLayout::Paged { block } => {
                let read = &ins[5];
                if read.dtype != DType::I32 {
                    return Err(ShapeError::AttentionDtype {
                        operand: "read",
                        expected: DType::I32,
                        actual: read.dtype,
                    });
                }
                let &[rows, blocks] = read.shape.as_slice() else {
                    return Err(ShapeError::AttentionOperand {
                        operand: "read",
                        expected: vec![batch, 1],
                        actual: read.shape.clone(),
                    });
                };
                if rows != batch || blocks == 0 {
                    return Err(ShapeError::AttentionOperand {
                        operand: "read",
                        expected: vec![batch, blocks.max(1)],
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
                if slots == 0 || k.shape != k_expected {
                    return Err(ShapeError::AttentionOperand {
                        operand: "k",
                        expected: vec![slots.max(1), hkv, dk],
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
            KeyLayout::Single => {
                let Some(&lk) = k.shape.get(2) else {
                    return Err(ShapeError::AttentionOperand {
                        operand: "k",
                        expected: vec![batch, hkv, lq, dk],
                        actual: k.shape.clone(),
                    });
                };
                let k_expected = [batch, hkv, lk, dk];
                if k.shape != k_expected {
                    return Err(ShapeError::AttentionOperand {
                        operand: "k",
                        expected: k_expected.to_vec(),
                        actual: k.shape.clone(),
                    });
                }
                let Some(&dv) = v.shape.get(3) else {
                    return Err(ShapeError::AttentionOperand {
                        operand: "v",
                        expected: vec![batch, hkv, lk, dk],
                        actual: v.shape.clone(),
                    });
                };
                let v_expected = [batch, hkv, lk, dv];
                if dv == 0 || lk == 0 || v.shape != v_expected {
                    return Err(ShapeError::AttentionOperand {
                        operand: "v",
                        expected: v_expected.to_vec(),
                        actual: v.shape.clone(),
                    });
                }
                (lk, dv)
            }
            KeyLayout::Split { .. } => {
                return Err(ShapeError::AttentionOperand {
                    operand: "k_shared",
                    expected: vec![batch, hkv, lq, dk],
                    actual: ins[5].shape.clone(),
                });
            }
        };
        let ids_expected = [batch, 1, lq, self.k];
        if ids.shape != ids_expected {
            return Err(ShapeError::AttentionOperand {
                operand: "ids",
                expected: ids_expected.to_vec(),
                actual: ids.shape.clone(),
            });
        }
        if pos.shape != [batch, lq] {
            return Err(ShapeError::AttentionOperand {
                operand: "pos",
                expected: vec![batch, lq],
                actual: pos.shape.clone(),
            });
        }
        Ok(SelectedAttentionLayout {
            batch,
            hq,
            lq,
            lk,
            dk,
            dv,
        })
    }
}

/// The typing rule of `SelectedAttention`: the dense attention's output `[B, Hq, Lq, Dv]`.
pub(super) fn infer_selected_attention(
    ins: &[TensorType],
    attrs: &SelectedAttentionAttrs,
) -> Result<TensorType, ShapeError> {
    let layout = attrs.layout(ins)?;
    Ok(TensorType::new(
        vec![layout.batch, layout.hq, layout.lq, layout.dv],
        ins[0].dtype,
    ))
}
