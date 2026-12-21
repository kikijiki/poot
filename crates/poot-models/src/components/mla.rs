//! Multi-head latent attention (DeepSeek-V2 and later), one body for every phase.
//!
//! The keys and values of every head are rebuilt from one shared low-rank latent per position. A
//! step carries only the normalized latent `c` (`kv_lora_rank` wide) and the shared rotated key
//! slice (`qk_rope_head_dim` wide), each as a one-head cache in the layout the step chose (a
//! private `[rows, 1, capacity, d]` cache, or one `[pool_slots, 1, d]` pool), written by
//! [`attention::carried_cache`](super::attention::carried_cache) exactly as dense attention's K and
//! V are.
//!
//! Decode and short verify windows absorb the per-head key and value up projections across the
//! attention when doing so saves multiply-accumulates and the up projection is stored as dense
//! float words: each head's `q_nope` absorbs the key slice to `[rows, heads, tokens, kv_lora_rank]`
//! and joins `q_pe` to attend directly over the one-head cached latent and rotated key slice
//! (with the cached latent as the value), and the latent attention output projects through each
//! head's value slice to `v_head_dim` before the output projection. Longer prefill chunks, and
//! layers whose fused `kv_b_proj` is stored packed, expand the cached latent into per-head
//! `k_nope` and `v`, join the shared rotated slice onto each head's key and attend under the
//! causal-over-cache mask.
//!
//! Q is a plain projection or the low-rank `q_a -> norm -> q_b`; either way it splits per head into
//! an unrotated and a rotated slice. The rotary pairing is DeepSeek's interleaved one
//! (`view_as_complex` of adjacent pairs).
//!
//! The up projection is stored either as HF's one `kv_b_proj` (`[heads * (nope + v), rank]`) or as
//! llama.cpp's two per-head tensors, `k_b` `[heads, rank, nope]` and `v_b` `[heads, v, rank]`,
//! which the graph contracts in their stored orientation (ADR-0103: nothing is rebuilt into a
//! derived buffer).
//!
//! A family may narrow which cached positions a query attends to ([`SelectorView`]): DeepSeek sparse
//! attention hands the causal mask and the low-rank query to a selector and attends under the mask
//! it returns.

use poot_graph_ir::{Builder, ElementwiseBinOp, RedOp, Traced, ops};
use poot_weights::{AttnRole, HandleFormat, MlaRole, WeightId, WeightMap, WeightRole};

use super::attention::{CacheDims, carried_cache, first_writes};
use super::linear::{Weight, WeightError, linear};
use super::norm::{NormParams, norm};
use super::rope::{RopeParams, apply_rope, rope_rows};
use super::standard::{ParamError, Step};
use crate::model::ConfigReason;
use crate::model::{TraceError, WiringError};

/// How the per-head keys and values are stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvForm {
    /// HF's one `kv_b_proj`, `[heads * (nope + v), kv_lora_rank]`.
    Fused,
    /// llama.cpp's `k_b` `[heads, kv_lora_rank, nope]` and `v_b` `[heads, v, kv_lora_rank]`.
    Split,
}

/// Checked MLA parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MlaParams {
    heads: usize,
    kv_rank: usize,
    q_rank: Option<usize>,
    nope: usize,
    rope_dim: usize,
    v_dim: usize,
    norm: NormParams,
    rope: RopeParams,
    scale: f32,
    kv: KvForm,
}

/// The dimensions of an [`MlaParams`] layer: `heads` heads of `nope + rope_dim` query/key width and `v_dim` value
/// width over a `kv_rank`-wide latent; the query is low-rank when `q_rank` is set.
#[derive(Clone, Copy, Debug)]
pub struct MlaDims {
    /// The attention head count.
    pub heads: usize,
    /// The width of the cached latent.
    pub kv_rank: usize,
    /// The width of the low-rank query, if the query is low-rank.
    pub q_rank: Option<usize>,
    /// The query/key channels that are not rotated.
    pub nope: usize,
    /// The rotated query/key channels.
    pub rope_dim: usize,
    /// The per-head value width.
    pub v_dim: usize,
}

impl MlaParams {
    /// A layer of `dims`. `rope` is the rotation of the rotated slice (its width is `dims.rope_dim`) and `scale`
    /// the score scale (the family's: it carries YaRN's softmax correction).
    pub fn new(
        dims: MlaDims,
        norm: NormParams,
        rope: RopeParams,
        scale: f32,
        kv: KvForm,
    ) -> Result<Self, ParamError> {
        let MlaDims {
            heads,
            kv_rank,
            q_rank,
            nope,
            rope_dim,
            v_dim,
        } = dims;
        for (field, value) in [
            ("num_attention_heads", heads),
            ("kv_lora_rank", kv_rank),
            ("qk_nope_head_dim", nope),
            ("qk_rope_head_dim", rope_dim),
            ("v_head_dim", v_dim),
        ] {
            if value == 0 {
                return Err(ParamError::new(field, ConfigReason::Zero));
            }
        }
        if q_rank == Some(0) {
            return Err(ParamError::new("q_lora_rank", ConfigReason::Zero));
        }
        if rope.rotary() != rope_dim {
            return Err(ParamError::new(
                "qk_rope_head_dim",
                ConfigReason::Unsupported,
            ));
        }
        if !(scale.is_finite() && scale > 0.0) {
            return Err(ParamError::new("scale", ConfigReason::NotFinitePositive));
        }
        Ok(Self {
            heads,
            kv_rank,
            q_rank,
            nope,
            rope_dim,
            v_dim,
            norm,
            rope,
            scale,
            kv,
        })
    }

    /// The attention head count.
    pub fn heads(&self) -> usize {
        self.heads
    }

    /// The per-head query/key width the scores contract over.
    pub fn qk_dim(&self) -> usize {
        self.nope + self.rope_dim
    }

    /// The rank of the low-rank query bottleneck, or `None` when Q is one plain projection.
    pub fn q_rank(&self) -> Option<usize> {
        self.q_rank
    }

    /// The rotation of the rotated slice.
    pub fn rope(&self) -> RopeParams {
        self.rope
    }

    /// The score scale.
    pub fn scale(&self) -> f32 {
        self.scale
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Query {
    Plain(Weight),
    LowRank {
        a: Weight,
        a_norm: Weight,
        b: Weight,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum KvUp {
    Fused { up: Weight, packed: bool },
    Split { k: Weight, v: Weight },
}

impl KvUp {
    /// Whether the up projection can be split and contracted along `nope` in place: a packed
    /// `kv_b_proj` decodes only inside a contraction over its `kv_lora_rank` axis, so it takes the
    /// latent-expansion path.
    fn can_absorb(&self) -> bool {
        match self {
            Self::Fused { packed, .. } => !packed,
            Self::Split { .. } => true,
        }
    }
}

/// A layer's MLA projections.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MlaWeights {
    q: Query,
    kv_a: Weight,
    kv_a_norm: Weight,
    kv_up: KvUp,
    o: Weight,
}

impl MlaWeights {
    /// Resolves layer `layer`'s query, latent KV, up-projection and output tensors from `map` and
    /// checks each shape against `p` and the model `width`; a missing or mis-shaped tensor is a typed
    /// [`WeightError`].
    pub fn new(
        map: &WeightMap,
        layer: usize,
        width: usize,
        p: &MlaParams,
    ) -> Result<Self, WeightError> {
        let mla = |role, shape: &[usize]| {
            Weight::new(map, WeightId::layer(layer, WeightRole::Mla(role)), shape)
        };
        let attn = |role, shape: &[usize]| {
            Weight::new(map, WeightId::layer(layer, WeightRole::Attn(role)), shape)
        };
        let (h, qk) = (p.heads, p.qk_dim());
        let q = match p.q_rank {
            Some(r) => Query::LowRank {
                a: mla(MlaRole::QA, &[r, width])?,
                a_norm: mla(MlaRole::QANorm, &[r])?,
                b: mla(MlaRole::QB, &[h * qk, r])?,
            },
            None => Query::Plain(attn(AttnRole::Q, &[h * qk, width])?),
        };
        let kv_up = match p.kv {
            KvForm::Fused => {
                let id = WeightId::layer(layer, WeightRole::Mla(MlaRole::KvB));
                let up = Weight::new(map, id, &[h * (p.nope + p.v_dim), p.kv_rank])?;
                let packed = map
                    .handle(id)
                    .is_some_and(|handle| matches!(handle.format, HandleFormat::Packed(_)));
                KvUp::Fused { up, packed }
            }
            KvForm::Split => KvUp::Split {
                k: mla(MlaRole::KB, &[h, p.kv_rank, p.nope])?,
                v: mla(MlaRole::VB, &[h, p.v_dim, p.kv_rank])?,
            },
        };
        Ok(Self {
            q,
            kv_a: mla(MlaRole::KvA, &[p.kv_rank + p.rope_dim, width])?,
            kv_a_norm: mla(MlaRole::KvANorm, &[p.kv_rank])?,
            kv_up,
            o: attn(AttnRole::O, &[width, h * p.v_dim])?,
        })
    }
}

/// Replaces the causal mask of the attention with the one a selector builds from [`SelectorView`].
pub type Selector<'a> = &'a dyn Fn(&Builder, SelectorView) -> Result<Traced, TraceError>;

/// What a selector sees of the attention it narrows.
#[derive(Clone, Copy, Debug)]
pub struct SelectorView {
    /// The normalized low-rank query `[rows, tokens, q_rank]`.
    pub qr: Traced,
    /// The causal-over-cache additive mask `[rows, 1, tokens, capacity]`.
    pub mask: Traced,
}

/// Whether absorbing the per-head key and value projections into the query and the latent
/// attention output does fewer multiply-accumulates than expanding the whole cached latent.
fn should_absorb(p: &MlaParams, tokens: usize, capacity: usize) -> bool {
    let (t, cap) = (tokens as u128, capacity as u128);
    let (rank, nope, rd, vd) = (
        p.kv_rank as u128,
        p.nope as u128,
        p.rope_dim as u128,
        p.v_dim as u128,
    );
    let proj = rank * (nope + vd);
    let expand = cap * proj + t * cap * (nope + rd + vd);
    let absorb = t * proj + t * cap * (2 * rank + rd);
    absorb < expand
}

/// MLA of `x` (`[rows, tokens, width]`) at layer `layer`: `[rows, tokens, width]`. The layer's two
/// caches (`kv.l{layer}.c`, `kv.l{layer}.rope`) are carried by `step`. With a `select`or the
/// attention runs under the mask it returns in place of the causal one; a selector needs the
/// low-rank query, which the family guarantees by refusing a plain query beside one.
pub fn mla(
    b: &Builder,
    step: &Step,
    layer: usize,
    x: Traced,
    w: &MlaWeights,
    p: &MlaParams,
    select: Option<Selector<'_>>,
) -> Result<Traced, TraceError> {
    let shape = step.shape();
    let absorb = w.kv_up.can_absorb() && should_absorb(p, shape.tokens.get(), shape.capacity.get());
    mla_mode(b, step, (layer, absorb), x, w, p, select)
}

fn mla_mode(
    b: &Builder,
    step: &Step,
    (layer, absorb): (usize, bool),
    x: Traced,
    w: &MlaWeights,
    p: &MlaParams,
    select: Option<Selector<'_>>,
) -> Result<Traced, TraceError> {
    let shape = step.shape();
    let (rows, t, cap) = (shape.rows.get(), shape.tokens.get(), shape.capacity.get());
    let (h, qk, nope, rd, vd, rank) = (p.heads, p.qk_dim(), p.nope, p.rope_dim, p.v_dim, p.kv_rank);
    let rope = rope_rows(b, p.rope, step.pos(), cap)?;

    // Q: the whole per-head query, its trailing slice rotated.
    let (q, qr) = match &w.q {
        Query::Plain(q) => (linear(b, x, q, None)?, None),
        Query::LowRank { a, a_norm, b: up } => {
            let qr = norm(b, linear(b, x, a, None)?, a_norm, p.norm)?;
            (linear(b, qr, up, None)?, Some(qr))
        }
    };
    if select.is_some() && qr.is_none() {
        return Err(WiringError::SelectorWithoutLowRankQuery.into());
    }
    let q = b.transpose(b.reshape(q, vec![rows, t, h, qk])?, vec![0, 2, 1, 3])?;
    let q_pe = apply_rope(b, b.slice(q, 3, nope, qk)?, &rope)?;
    let q_nope = b.slice(q, 3, 0, nope)?;
    let q_expanded = if !absorb {
        Some(b.concat(3, &[q_nope, q_pe])?)
    } else {
        None
    };

    // The shared latent and rotated key slice of the new tokens.
    let kv_a = linear(b, x, &w.kv_a, None)?;
    let c_new = norm(b, b.slice(kv_a, 2, 0, rank)?, &w.kv_a_norm, p.norm)?;
    let c_new = b.reshape(c_new, vec![rows, 1, t, rank])?;
    let k_pe_new = b.reshape(b.slice(kv_a, 2, rank, rank + rd)?, vec![rows, 1, t, rd])?;
    let k_pe_new = apply_rope(b, k_pe_new, &rope)?;

    let write_at = first_writes(b, step)?;
    let latent_dims = CacheDims {
        kv_heads: 1,
        head_dim: rank,
    };
    let c = carried_cache(b, step, &write_at, layer, "c", c_new, latent_dims)?;
    let rope_cache_dims = CacheDims {
        kv_heads: 1,
        head_dim: rd,
    };
    let k_pe = carried_cache(b, step, &write_at, layer, "rope", k_pe_new, rope_cache_dims)?;

    let out = if let Some(q) = q_expanded {
        // Every head's keys and values from the whole cached latent.
        let (k_nope, v) = match &w.kv_up {
            KvUp::Fused { up, .. } => {
                let c = b.reshape(c, vec![rows, cap, rank])?;
                let kv = linear(b, c, up, None)?;
                let kv = b.transpose(
                    b.reshape(kv, vec![rows, cap, h, nope + vd])?,
                    vec![0, 2, 1, 3],
                )?;
                (b.slice(kv, 3, 0, nope)?, b.slice(kv, 3, nope, nope + vd)?)
            }
            KvUp::Split { k, v } => {
                // `c [rows, 1, cap, rank]` against each head's `k_b [rank, nope]` as stored and
                // `v_b [v, rank]` transposed: `[rows, heads, cap, ..]`.
                let k = b.reshape(k.declare_f32(b)?, vec![1, h, rank, nope])?;
                let v = b.transpose(
                    b.reshape(v.declare_f32(b)?, vec![1, h, vd, rank])?,
                    vec![0, 1, 3, 2],
                )?;
                (b.matmul(c, k)?, b.matmul(c, v)?)
            }
        };
        let k = b.concat(3, &[k_nope, ops::repeat_kv(b, k_pe, h)?])?;

        let mask = ops::causal_mask_from_pos(b, step.pos(), cap, None)?;
        let mask = match (select, qr) {
            (Some(select), Some(qr)) => select(b, SelectorView { qr, mask })?,
            (Some(_), None) => unreachable!("checked before cache updates"),
            (None, _) => mask,
        };
        let out = ops::attention_masked(b, q, k, v, 1, p.scale, mask)?;
        b.reshape(b.transpose(out, vec![0, 2, 1, 3])?, vec![rows, t, h * vd])?
    } else {
        // Weight-absorbed MLA: each head's `q_nope` contracts with `w_uk` to `kv_rank`, every
        // head attends directly over the one-head `[c, k_pe]` key and `c` value (heads folded
        // onto the query-position axis so wide latents keep one head's register state per
        // workgroup), and the latent output contracts with `w_uv` back to `v_dim`.
        //
        // At `m == 1` (`rows == 1 && tokens == 1`), each per-head matrix-vector product lowers to
        // one `FusedRow` (`LayoutDemand::Any`), reading `kv_b_proj` slices or stored `k_b`/`v_b`
        // slabs in place as zero-copy views without intermediate slice/transpose buffers; at
        // `m > 1`, batched `MatMul` takes `BatchedTileable`.
        let m = rows * t;
        let (q_abs, w_uv) = if m == 1 {
            let (w_uk_nk, w_uv_nk) = match &w.kv_up {
                KvUp::Fused { up, .. } => {
                    let kv_b = b.reshape(up.declare_f32(b)?, vec![h, nope + vd, rank])?;
                    let w_uk = b.transpose(b.slice(kv_b, 1, 0, nope)?, vec![0, 2, 1])?;
                    let w_uv = b.slice(kv_b, 1, nope, nope + vd)?;
                    (w_uk, w_uv)
                }
                KvUp::Split { k, v } => (k.declare_f32(b)?, v.declare_f32(b)?),
            };
            let q_bcast = b.broadcast(b.reshape(q_nope, vec![h, 1, nope])?, vec![h, rank, nope])?;
            let q_abs_h = b.reduce(
                RedOp::Sum,
                b.binary(ElementwiseBinOp::Mul, q_bcast, w_uk_nk)?,
                2,
                true,
            )?;
            (b.reshape(q_abs_h, vec![1, 1, h, rank])?, w_uv_nk)
        } else {
            let (w_uk, w_uv) = match &w.kv_up {
                KvUp::Fused { up, .. } => {
                    let kv_b = b.reshape(up.declare_f32(b)?, vec![h, nope + vd, rank])?;
                    let w_uk = b.slice(kv_b, 1, 0, nope)?;
                    let w_uv = b.transpose(b.slice(kv_b, 1, nope, nope + vd)?, vec![0, 2, 1])?;
                    (w_uk, w_uv)
                }
                KvUp::Split { k, v } => (
                    b.transpose(k.declare_f32(b)?, vec![0, 2, 1])?,
                    b.transpose(v.declare_f32(b)?, vec![0, 2, 1])?,
                ),
            };
            let q_nope_h = if rows == 1 {
                b.reshape(q_nope, vec![h, t, nope])?
            } else {
                b.reshape(b.transpose(q_nope, vec![1, 0, 2, 3])?, vec![h, m, nope])?
            };
            let q_abs_h = b.matmul(q_nope_h, w_uk)?;
            let q_abs = b.transpose(
                b.reshape(q_abs_h, vec![h, rows, t, rank])?,
                vec![1, 2, 0, 3],
            )?;
            (q_abs, w_uv)
        };
        let q_pe_th = if t == 1 {
            b.reshape(q_pe, vec![rows, 1, h, rd])?
        } else {
            b.transpose(q_pe, vec![0, 2, 1, 3])?
        };
        let q_mqa = b.reshape(
            b.concat(3, &[q_abs, q_pe_th])?,
            vec![rows, 1, t * h, rank + rd],
        )?;
        let k_mqa = b.concat(3, &[c, k_pe])?;
        let mask = match (select, qr) {
            (Some(select), Some(qr)) => {
                let causal = ops::causal_mask_from_pos(b, step.pos(), cap, None)?;
                let selected = select(b, SelectorView { qr, mask: causal })?;
                if h == 1 {
                    selected
                } else {
                    b.reshape(
                        b.broadcast(
                            b.reshape(selected, vec![rows, 1, t, 1, cap])?,
                            vec![rows, 1, t, h, cap],
                        )?,
                        vec![rows, 1, t * h, cap],
                    )?
                }
            }
            (Some(_), None) => unreachable!("checked before cache updates"),
            (None, _) => {
                let pos = if h == 1 {
                    step.pos()
                } else {
                    b.reshape(
                        b.broadcast(b.reshape(step.pos(), vec![rows, t, 1])?, vec![rows, t, h])?,
                        vec![rows, t * h],
                    )?
                };
                ops::causal_mask_from_pos(b, pos, cap, None)?
            }
        };
        let attn = ops::attention_masked(b, q_mqa, k_mqa, c, 1, p.scale, mask)?;
        if m == 1 {
            let attn_b = b.broadcast(b.reshape(attn, vec![h, 1, rank])?, vec![h, vd, rank])?;
            let v_out_h = b.reduce(
                RedOp::Sum,
                b.binary(ElementwiseBinOp::Mul, attn_b, w_uv)?,
                2,
                true,
            )?;
            b.reshape(v_out_h, vec![1, 1, h * vd])?
        } else {
            let attn_h = b.transpose(b.reshape(attn, vec![m, h, rank])?, vec![1, 0, 2])?;
            let v_out = b.matmul(attn_h, w_uv)?;
            b.reshape(b.transpose(v_out, vec![1, 0, 2])?, vec![rows, t, h * vd])?
        }
    };
    linear(b, out, &w.o, None)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use crate::components::rope_table::RopeFlavor;
    use poot_graph_ir::{Slot, TensorType};

    use super::*;
    use crate::components::standard::oracle::{self, Fx};
    use crate::components::testing::{CAP, step_shape};
    use crate::model::LogitRows;

    const WIDTH: usize = 6;
    const HEADS: usize = 2;
    const RANK: usize = 4;
    const Q_RANK: usize = 3;
    const NOPE: usize = 3;
    const ROPE: usize = 2;
    const V: usize = 5;
    const QK: usize = NOPE + ROPE;
    const THETA: f32 = 10_000.0;
    const EPS: f32 = 1e-6;
    const SCALE: f32 = 0.37;

    fn params(q_rank: Option<usize>, kv: KvForm) -> MlaParams {
        let rope = RopeParams::new(ROPE, THETA, &RopeFlavor::Plain)
            .unwrap()
            .interleaved();
        MlaParams::new(
            MlaDims {
                heads: HEADS,
                kv_rank: RANK,
                q_rank,
                nope: NOPE,
                rope_dim: ROPE,
                v_dim: V,
            },
            NormParams::new(EPS).unwrap(),
            rope,
            SCALE,
            kv,
        )
        .unwrap()
    }

    fn mla_id(role: MlaRole) -> WeightId {
        WeightId::layer(0, WeightRole::Mla(role))
    }

    fn attn_id(role: AttnRole) -> WeightId {
        WeightId::layer(0, WeightRole::Attn(role))
    }

    /// Every weight of a layer, the up projection in the form `kv` names; a split fixture is the
    /// same values re-laid per head from `fused`.
    fn fixture(q_rank: Option<usize>, kv: KvForm) -> Fx {
        let mut fx = Fx::new(31);
        match q_rank {
            Some(r) => {
                fx.f32(mla_id(MlaRole::QA), &[r, WIDTH]);
                fx.set(
                    mla_id(MlaRole::QANorm),
                    &[r],
                    vec![1.2, 0.8, 1.1][..r].to_vec(),
                );
                fx.bf16(mla_id(MlaRole::QB), &[HEADS * QK, r]);
            }
            None => fx.f32(attn_id(AttnRole::Q), &[HEADS * QK, WIDTH]),
        }
        fx.f32(mla_id(MlaRole::KvA), &[RANK + ROPE, WIDTH]);
        fx.set(mla_id(MlaRole::KvANorm), &[RANK], vec![0.9, 1.3, 1.0, 0.7]);
        fx.f32(attn_id(AttnRole::O), &[WIDTH, HEADS * V]);
        let fused = fused_up();
        match kv {
            KvForm::Fused => fx.set(mla_id(MlaRole::KvB), &[HEADS * (NOPE + V), RANK], fused),
            KvForm::Split => {
                // `k_b [h, rank, nope]` and `v_b [h, v, rank]` from `kv_b [h * (nope + v), rank]`.
                let (mut k, mut v) = (Vec::new(), Vec::new());
                for h in 0..HEADS {
                    let row = |c: usize, r: usize| fused[(h * (NOPE + V) + c) * RANK + r];
                    for r in 0..RANK {
                        k.extend((0..NOPE).map(|c| row(c, r)));
                    }
                    for c in 0..V {
                        v.extend((0..RANK).map(|r| row(NOPE + c, r)));
                    }
                }
                fx.set(mla_id(MlaRole::KB), &[HEADS, RANK, NOPE], k);
                fx.set(mla_id(MlaRole::VB), &[HEADS, V, RANK], v);
            }
        }
        fx
    }

    fn fused_up() -> Vec<f32> {
        oracle::random(HEADS * (NOPE + V) * RANK, 77)
    }

    /// The stored tensors of one layer in the form `kv`, by role: every graph const.
    fn weights(fx: &Fx, p: &MlaParams) -> MlaWeights {
        MlaWeights::new(&fx.map(), 0, WIDTH, p).unwrap()
    }

    struct Run {
        out: Vec<f32>,
        state: Vec<Vec<f32>>,
    }

    /// One chunk of `x` (`[tokens, WIDTH]`) from position `start` over `state` (zeros when empty).
    fn run(fx: &Fx, p: &MlaParams, x: &[f32], start: i32, state: &[Vec<f32>]) -> Run {
        let w = weights(fx, p);
        let tokens = x.len() / WIDTH;
        let b = Builder::for_tests();
        let step = Step::new(&b, step_shape(tokens, CAP, LogitRows::All)).unwrap();
        let xs = b
            .constant("x", TensorType::f32(vec![1, tokens, WIDTH]))
            .unwrap();
        let y = mla(&b, &step, 0, xs, &w, p, None).unwrap();
        let g = step.finish(b, y).unwrap();
        let zeros: Vec<Vec<f32>> = g
            .state()
            .map(|(si, _)| vec![0.0; g.aval(si).numel()])
            .collect();
        let state: Vec<&[f32]> = if state.is_empty() { &zeros } else { state }
            .iter()
            .map(Vec::as_slice)
            .collect();
        let ids: Vec<i32> = vec![0; tokens];
        let pos: Vec<i32> = (start..).take(tokens).collect();
        let (out, state) = fx.eval(
            &g,
            &[("x", x)],
            &[(Slot::Token, &ids), (Slot::Pos, &pos)],
            &state,
        );
        Run { out, state }
    }

    fn matvec(w: &[f32], rows: usize, k: usize, x: &[f64]) -> Vec<f64> {
        (0..rows)
            .map(|r| (0..k).map(|j| f64::from(w[r * k + j]) * x[j]).sum())
            .collect()
    }

    fn rms(x: &[f64], scale: &[f32]) -> Vec<f64> {
        let inv =
            1.0 / (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64 + f64::from(EPS)).sqrt();
        x.iter()
            .zip(scale)
            .map(|(v, s)| v * inv * f64::from(*s))
            .collect()
    }

    /// DeepSeek's interleaved rotation in f64: each adjacent pair `(a, b)` of `row` turns by
    /// `pos * theta^(-2i / d)`.
    fn rotate(row: &[f64], pos: usize) -> Vec<f64> {
        let mut out = row.to_vec();
        for i in 0..row.len() / 2 {
            let angle = pos as f64 * f64::from(THETA).powf(-2.0 * i as f64 / row.len() as f64);
            let (s, c) = angle.sin_cos();
            out[2 * i] = row[2 * i] * c - row[2 * i + 1] * s;
            out[2 * i + 1] = row[2 * i] * s + row[2 * i + 1] * c;
        }
        out
    }

    /// MLA over `x` from position 0, written straight from the definition in f64: the output of
    /// every token and the carried latent and rotated-key caches (`[cap, rank]`, `[cap, rope]`).
    fn reference(fx: &Fx, q_rank: Option<usize>, x: &[f32]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let tokens = x.len() / WIDTH;
        let value = |id| fx.values(id);
        let fused = fused_up();
        let (mut latent, mut kpe) = (Vec::new(), Vec::new());
        let (mut q_all, mut out) = (Vec::new(), Vec::new());
        for t in 0..tokens {
            let row: Vec<f64> = x[t * WIDTH..(t + 1) * WIDTH]
                .iter()
                .map(|&v| v.into())
                .collect();
            let q = match q_rank {
                Some(r) => {
                    let qa = matvec(&value(mla_id(MlaRole::QA)), r, WIDTH, &row);
                    let qr = rms(&qa, &value(mla_id(MlaRole::QANorm)));
                    matvec(&value(mla_id(MlaRole::QB)), HEADS * QK, r, &qr)
                }
                None => matvec(&value(attn_id(AttnRole::Q)), HEADS * QK, WIDTH, &row),
            };
            let mut q_heads = Vec::new();
            for h in 0..HEADS {
                let head = &q[h * QK..(h + 1) * QK];
                let mut full = head[..NOPE].to_vec();
                full.extend(rotate(&head[NOPE..], t));
                q_heads.push(full);
            }
            q_all.push(q_heads);
            let kv_a = matvec(&value(mla_id(MlaRole::KvA)), RANK + ROPE, WIDTH, &row);
            latent.push(rms(&kv_a[..RANK], &value(mla_id(MlaRole::KvANorm))));
            kpe.push(rotate(&kv_a[RANK..], t));
        }
        for (t, q_heads) in q_all.iter().enumerate() {
            let mut heads_out = Vec::new();
            for h in 0..HEADS {
                // The keys and values of every visible position from its latent.
                let expand = |j: usize| matvec(&fused, HEADS * (NOPE + V), RANK, &latent[j]);
                let scores: Vec<f64> = (0..=t)
                    .map(|j| {
                        let kv = expand(j);
                        let mut key = kv[h * (NOPE + V)..h * (NOPE + V) + NOPE].to_vec();
                        key.extend(&kpe[j]);
                        key.iter().zip(&q_heads[h]).map(|(a, b)| a * b).sum::<f64>()
                            * f64::from(SCALE)
                    })
                    .collect();
                let max = scores.iter().copied().fold(f64::MIN, f64::max);
                let exp: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
                let total: f64 = exp.iter().sum();
                let mut acc = vec![0.0; V];
                for (j, e) in exp.iter().enumerate() {
                    let kv = expand(j);
                    for c in 0..V {
                        acc[c] += e / total * kv[h * (NOPE + V) + NOPE + c];
                    }
                }
                heads_out.extend(acc);
            }
            out.extend(matvec(
                &value(attn_id(AttnRole::O)),
                WIDTH,
                HEADS * V,
                &heads_out,
            ));
        }
        let pad = |rows: &[Vec<f64>], d: usize| {
            let mut flat: Vec<f64> = rows.concat();
            flat.resize(CAP * d, 0.0);
            flat
        };
        (out, pad(&latent, RANK), pad(&kpe, ROPE))
    }

    fn inputs(tokens: usize) -> Vec<f32> {
        oracle::random(tokens * WIDTH, 5)
            .into_iter()
            .map(|v| 2.0 * v)
            .collect()
    }

    /// SC-002: MLA equals the f64 reference (outputs and both carried caches) for a plain and a
    /// low-rank query, with the up projection as HF's one tensor and as llama.cpp's split per-head
    /// pair; a chunk continued from the carried caches equals the whole prompt. Mutation: skip the
    /// RoPE rotation of the cached key slice (`k_pe_new`); every row goes red.
    #[test]
    fn mla_matches_an_f64_reference_in_every_form_and_chunks_continue() {
        let x = inputs(5);
        for q_rank in [None, Some(Q_RANK)] {
            let (want, want_latent, want_kpe) =
                reference(&fixture(q_rank, KvForm::Fused), q_rank, &x);
            for kv in [KvForm::Fused, KvForm::Split] {
                let fx = fixture(q_rank, kv);
                let p = params(q_rank, kv);
                let whole = run(&fx, &p, &x, 0, &[]);
                oracle::assert_matches_f64(&whole.out, &want, 1e-5);
                oracle::assert_matches_f64(&whole.state[0], &want_latent, 1e-5);
                oracle::assert_matches_f64(&whole.state[1], &want_kpe, 1e-5);

                let first = run(&fx, &p, &x[..3 * WIDTH], 0, &[]);
                let second = run(&fx, &p, &x[3 * WIDTH..], 3, &first.state);
                let continued = [first.out, second.out].concat();
                oracle::assert_matches_f64(&continued, &want, 1e-5);
                oracle::assert_matches_f64(&second.state[0], &want_latent, 1e-5);
            }
        }
    }

    /// Each weight matters: perturbing it changes the output, in every form.
    #[test]
    fn every_mla_weight_changes_the_output() {
        let x = inputs(4);
        for (q_rank, kv) in [
            (Some(Q_RANK), KvForm::Fused),
            (Some(Q_RANK), KvForm::Split),
            (None, KvForm::Fused),
        ] {
            let fx = fixture(q_rank, kv);
            let p = params(q_rank, kv);
            let base = run(&fx, &p, &x, 0, &[]).out;
            let ids: BTreeMap<_, _> = fx.map().iter().map(|(id, ..)| (id, ())).collect();
            for id in ids.into_keys() {
                let mut perturbed = fx.clone();
                perturbed.perturb(id);
                oracle::assert_differs(&run(&perturbed, &p, &x, 0, &[]).out, &base, id);
            }
        }
    }

    #[test]
    fn params_refuse_an_impossible_attention() {
        let rope = RopeParams::new(ROPE, THETA, &RopeFlavor::Plain).unwrap();
        let norm = NormParams::new(EPS).unwrap();
        let new = |heads, rope_dim, scale| {
            let dims = MlaDims {
                heads,
                kv_rank: RANK,
                q_rank: None,
                nope: NOPE,
                rope_dim,
                v_dim: V,
            };
            MlaParams::new(dims, norm, rope, scale, KvForm::Fused)
        };
        assert_eq!(
            new(0, ROPE, 1.0),
            Err(ParamError::new("num_attention_heads", ConfigReason::Zero))
        );
        assert_eq!(
            new(2, ROPE + 2, 1.0),
            Err(ParamError::new(
                "qk_rope_head_dim",
                ConfigReason::Unsupported
            ))
        );
        assert_eq!(
            new(2, ROPE, f32::NAN),
            Err(ParamError::new("scale", ConfigReason::NotFinitePositive))
        );
    }

    /// Build `fixture(q_rank, kv)` with the up-projection weights stored in BF16 when `bf16_up`.
    fn fixture_up_dtype(q_rank: Option<usize>, kv: KvForm, bf16_up: bool) -> Fx {
        let mut fx = fixture(q_rank, kv);
        if bf16_up {
            match kv {
                KvForm::Fused => fx.bf16(mla_id(MlaRole::KvB), &[HEADS * (NOPE + V), RANK]),
                KvForm::Split => {
                    fx.bf16(mla_id(MlaRole::KB), &[HEADS, RANK, NOPE]);
                    fx.bf16(mla_id(MlaRole::VB), &[HEADS, V, RANK]);
                }
            }
        }
        fx
    }

    fn assert_close(got: &[f32], want: &[f32], tol: f32, label: &str) {
        assert_eq!(got.len(), want.len(), "{label}: length mismatch");
        for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
            assert!(
                (g - w).abs() <= tol,
                "{label}[{i}]: got {g}, want {w} (diff {}, tol {tol})",
                (g - w).abs()
            );
        }
    }

    struct StepEval<'a> {
        dims: (usize, usize, usize),
        x: &'a [f32],
        pos: &'a [i32],
        state: &'a [Vec<f32>; 2],
        paged: Option<(usize, &'a [i32], &'a [i32])>,
        select: Option<Selector<'a>>,
    }

    fn eval_mla_step(fx: &Fx, p: &MlaParams, absorb: Option<bool>, req: StepEval<'_>) -> Run {
        use std::num::NonZeroUsize;

        use crate::model::{KvLayout, StepShape};

        let StepEval {
            dims: (rows, t, cap),
            x,
            pos,
            state,
            paged,
            select,
        } = req;
        let w = weights(fx, p);
        let b = Builder::for_tests();
        let kv = match paged {
            None => KvLayout::Contiguous,
            Some((pool_slots, ..)) => KvLayout::Paged {
                pool_slots: NonZeroUsize::new(pool_slots).unwrap(),
                seqs: NonZeroUsize::new(rows).unwrap(),
            },
        };
        let step = Step::new(
            &b,
            StepShape::new(
                NonZeroUsize::new(rows).unwrap(),
                NonZeroUsize::new(t).unwrap(),
                NonZeroUsize::new(cap).unwrap(),
            )
            .with_kv(kv)
            .with_logits(LogitRows::All),
        )
        .unwrap();
        let xs = b
            .constant("x", TensorType::f32(vec![rows, t, WIDTH]))
            .unwrap();
        let y = match absorb {
            Some(mode) => mla_mode(&b, &step, (0, mode), xs, &w, p, select).unwrap(),
            None => mla(&b, &step, 0, xs, &w, p, select).unwrap(),
        };
        let g = step.finish(b, y).unwrap();
        let tokens = vec![0; rows * t];
        let sequences: Vec<i32> = (0..rows as i32).collect();
        let named: Vec<(&str, &[i32])> = match paged {
            None => Vec::new(),
            Some((_, _, write)) => vec![
                ("activation.state_read", &sequences),
                ("writemap.write", write),
            ],
        };
        let table: Vec<f32> = paged
            .map(|(_, table, _)| table.iter().map(|&block| block as f32).collect())
            .unwrap_or_default();
        let states: Vec<&[f32]> = match paged {
            None => vec![&state[0], &state[1]],
            Some(_) => vec![&table, &state[0], &state[1]],
        };
        let (out, carried) = fx.eval_named(
            &g,
            &[("x", x)],
            &[(Slot::Token, &tokens), (Slot::Pos, pos)],
            &named,
            &states,
        );
        let pools = match paged {
            None => carried,
            Some(_) => carried.into_iter().skip(1).collect(),
        };
        Run { out, state: pools }
    }

    /// Deterministic sparse selector for parity testing: masks every odd key slot (`j % 2 == 1`)
    /// with [`ops::MASK_HIDDEN`] and also drops slot 2 whenever `qr[.., 0] <= 0.0`, exercising both
    /// `view.qr` (`[rows, tokens, q_rank]`) and head broadcasting of the returned mask.
    fn odd_slot_selector(b: &Builder, view: SelectorView) -> Result<Traced, TraceError> {
        use poot_graph_ir::{ElementwiseUnOp, Scalar};

        let mask_shape = b.aval(view.mask)?.shape;
        let (rows, tokens, cap) = (mask_shape[0], mask_shape[2], mask_shape[3]);
        assert_eq!(b.aval(view.qr)?.shape, vec![rows, tokens, Q_RANK]);

        let j = b.reshape(b.iota_i32(cap)?, vec![1, 1, 1, cap])?;
        let odd = b.broadcast(
            b.binary_scalar(ElementwiseBinOp::And, j, Scalar::I32(1))?,
            vec![rows, 1, tokens, cap],
        )?;
        let zero = b.binary_scalar(ElementwiseBinOp::Mul, view.mask, Scalar::F32(0.0))?;
        let hidden = b.binary_scalar(ElementwiseBinOp::Add, zero, Scalar::F32(ops::MASK_HIDDEN))?;
        let base = b.select(odd, hidden, view.mask)?;

        // Also drop slot 2 when `qr[.., 0] <= 0.0` so `view.qr` participates numerically.
        let ge2 = b.binary_scalar(ElementwiseBinOp::Ge, j, Scalar::I32(2))?;
        let ge3 = b.binary_scalar(ElementwiseBinOp::Ge, j, Scalar::I32(3))?;
        let is_slot2 = b.broadcast(
            b.binary(ElementwiseBinOp::Sub, ge2, ge3)?,
            vec![rows, 1, tokens, cap],
        )?;
        let slot2_bias = b.select(is_slot2, hidden, zero)?;
        let qr0 = b.broadcast(
            b.reshape(b.slice(view.qr, 2, 0, 1)?, vec![rows, 1, tokens, 1])?,
            vec![rows, 1, tokens, cap],
        )?;
        let qr_nonpos = b.binary_scalar(
            ElementwiseBinOp::Ge,
            b.unary(ElementwiseUnOp::Neg, qr0)?,
            Scalar::F32(0.0),
        )?;
        Ok(b.binary(
            ElementwiseBinOp::Add,
            base,
            b.binary(ElementwiseBinOp::Mul, qr_nonpos, slot2_bias)?,
        )?)
    }

    /// Absorbed MLA (`mla_mode(..., true)`), latent-expansion MLA (`mla_mode(..., false)`), and
    /// automatic `mla` agree numerically on outputs and carried caches across `KvForm::Fused` and
    /// `KvForm::Split` (F32 and BF16 weights), plain and low-rank queries, private contiguous and
    /// paged KV caches, multi-row batches, single-token decode, multi-token speculative verify
    /// windows, and sparse `SelectorView` masks.
    #[test]
    fn absorbed_and_expanded_mla_agree_across_forms_caches_selectors_and_verify_windows() {
        use crate::model::KV_BLOCK;

        let block = KV_BLOCK.get();
        let cap = 2 * block;
        for bf16_up in [false, true] {
            // 1. Contiguous cache (`rows = 1` and `rows = 2`): prefill 4 -> decode 1 -> verify 3,
            // with and without `SelectorView`.
            for q_rank in [None, Some(Q_RANK)] {
                let p_fused = params(q_rank, KvForm::Fused);
                assert!(should_absorb(&p_fused, 1, cap));
                assert!(should_absorb(&p_fused, 3, cap));

                for kv in [KvForm::Fused, KvForm::Split] {
                    let fx = fixture_up_dtype(q_rank, kv, bf16_up);
                    let p = params(q_rank, kv);
                    let selectors: &[Option<Selector<'_>>] = if q_rank.is_some() {
                        &[None, Some(&odd_slot_selector)]
                    } else {
                        &[None]
                    };
                    for &select in selectors {
                        for rows in [1, 2] {
                            let empty =
                                [vec![0.0; rows * cap * RANK], vec![0.0; rows * cap * ROPE]];
                            let x_pre = oracle::random(rows * 4 * WIDTH, 101 + rows as u64);
                            let pos_pre: Vec<i32> = (0..rows).flat_map(|_| 0..4).collect();
                            let run_mode = |mode| {
                                eval_mla_step(
                                    &fx,
                                    &p,
                                    mode,
                                    StepEval {
                                        dims: (rows, 4, cap),
                                        x: &x_pre,
                                        pos: &pos_pre,
                                        state: &empty,
                                        paged: None,
                                        select,
                                    },
                                )
                            };
                            let pre_exp = run_mode(Some(false));
                            let pre_abs = run_mode(Some(true));
                            let pre_state: [Vec<f32>; 2] =
                                pre_abs.state.clone().try_into().unwrap();
                            let pre_ref_state: [Vec<f32>; 2] =
                                pre_exp.state.clone().try_into().unwrap();
                            assert_close(
                                &pre_abs.out,
                                &pre_exp.out,
                                1e-5,
                                "prefill absorbed vs expanded",
                            );
                            assert_close(
                                &pre_state[0],
                                &pre_ref_state[0],
                                1e-5,
                                "prefill latent state",
                            );

                            // Decode step (`t = 1`) at distinct per-row positions `[4]` / `[4, 3]`.
                            let x_dec = oracle::random(rows * WIDTH, 202 + rows as u64);
                            let pos_dec: Vec<i32> = (0..rows).map(|r| 4 - r as i32).collect();
                            let dec_exp = eval_mla_step(
                                &fx,
                                &p,
                                Some(false),
                                StepEval {
                                    dims: (rows, 1, cap),
                                    x: &x_dec,
                                    pos: &pos_dec,
                                    state: &pre_ref_state,
                                    paged: None,
                                    select,
                                },
                            );
                            let dec_abs = eval_mla_step(
                                &fx,
                                &p,
                                Some(true),
                                StepEval {
                                    dims: (rows, 1, cap),
                                    x: &x_dec,
                                    pos: &pos_dec,
                                    state: &pre_state,
                                    paged: None,
                                    select,
                                },
                            );
                            let dec_auto = eval_mla_step(
                                &fx,
                                &p,
                                None,
                                StepEval {
                                    dims: (rows, 1, cap),
                                    x: &x_dec,
                                    pos: &pos_dec,
                                    state: &pre_state,
                                    paged: None,
                                    select,
                                },
                            );
                            assert_close(
                                &dec_abs.out,
                                &dec_exp.out,
                                1e-5,
                                "decode absorbed vs expanded",
                            );
                            assert_close(
                                &dec_auto.out,
                                &dec_abs.out,
                                1e-6,
                                "decode auto selects absorbed",
                            );
                            if select.is_some() {
                                let dec_unselected = eval_mla_step(
                                    &fx,
                                    &p,
                                    Some(true),
                                    StepEval {
                                        dims: (rows, 1, cap),
                                        x: &x_dec,
                                        pos: &pos_dec,
                                        state: &pre_state,
                                        paged: None,
                                        select: None,
                                    },
                                );
                                assert!(
                                    dec_abs
                                        .out
                                        .iter()
                                        .zip(&dec_unselected.out)
                                        .any(|(a, b)| (a - b).abs() > 1e-4),
                                    "selector must narrow attended positions"
                                );
                            }

                            // Multi-token verify window (`t = 3`) continuing from `dec`.
                            let dec_state: [Vec<f32>; 2] =
                                dec_abs.state.clone().try_into().unwrap();
                            let dec_ref_state: [Vec<f32>; 2] =
                                dec_exp.state.clone().try_into().unwrap();
                            let x_ver = oracle::random(rows * 3 * WIDTH, 303 + rows as u64);
                            let pos_ver: Vec<i32> = (0..rows)
                                .flat_map(|r| {
                                    let base = 5 - r as i32;
                                    base..base + 3
                                })
                                .collect();
                            let ver_exp = eval_mla_step(
                                &fx,
                                &p,
                                Some(false),
                                StepEval {
                                    dims: (rows, 3, cap),
                                    x: &x_ver,
                                    pos: &pos_ver,
                                    state: &dec_ref_state,
                                    paged: None,
                                    select,
                                },
                            );
                            let ver_abs = eval_mla_step(
                                &fx,
                                &p,
                                Some(true),
                                StepEval {
                                    dims: (rows, 3, cap),
                                    x: &x_ver,
                                    pos: &pos_ver,
                                    state: &dec_state,
                                    paged: None,
                                    select,
                                },
                            );
                            let ver_auto = eval_mla_step(
                                &fx,
                                &p,
                                None,
                                StepEval {
                                    dims: (rows, 3, cap),
                                    x: &x_ver,
                                    pos: &pos_ver,
                                    state: &dec_state,
                                    paged: None,
                                    select,
                                },
                            );
                            assert_close(
                                &ver_abs.out,
                                &ver_exp.out,
                                1e-5,
                                "verify window absorbed vs expanded",
                            );
                            assert_close(
                                &ver_auto.out,
                                &ver_abs.out,
                                1e-6,
                                "verify window auto selects absorbed",
                            );
                        }
                    }
                }
            }

            // 2. Paged KV cache (`rows = 2`, non-sequential block table `[2, 0, 3, 1]`): prefill 4 ->
            // decode 1 -> verify 3, across `KvForm::Fused` and `KvForm::Split`, with and without
            // `SelectorView`.
            let pool_slots = 4 * block;
            let table = [2i32, 0, 3, 1];
            let slot_of = |row: usize, pos: usize| -> i32 {
                let blk = table[row * (cap / block) + pos / block] as usize;
                (blk * block + pos % block) as i32
            };
            for kv in [KvForm::Fused, KvForm::Split] {
                let fx = fixture_up_dtype(Some(Q_RANK), kv, bf16_up);
                let p = params(Some(Q_RANK), kv);
                for select in [None, Some(&odd_slot_selector as Selector<'_>)] {
                    let empty_pool = [vec![0.0; pool_slots * RANK], vec![0.0; pool_slots * ROPE]];
                    let x_pre = oracle::random(2 * 4 * WIDTH, 404);
                    let pos_pre = [0, 1, 2, 3, 0, 1, 2, 3];
                    let write_pre: Vec<i32> = (0..2)
                        .flat_map(|r| (0..4).map(move |t| slot_of(r, t)))
                        .collect();
                    let pre_exp = eval_mla_step(
                        &fx,
                        &p,
                        Some(false),
                        StepEval {
                            dims: (2, 4, cap),
                            x: &x_pre,
                            pos: &pos_pre,
                            state: &empty_pool,
                            paged: Some((pool_slots, &table, &write_pre)),
                            select,
                        },
                    );
                    let pre_abs = eval_mla_step(
                        &fx,
                        &p,
                        Some(true),
                        StepEval {
                            dims: (2, 4, cap),
                            x: &x_pre,
                            pos: &pos_pre,
                            state: &empty_pool,
                            paged: Some((pool_slots, &table, &write_pre)),
                            select,
                        },
                    );
                    assert_close(
                        &pre_abs.out,
                        &pre_exp.out,
                        1e-5,
                        "paged prefill absorbed vs expanded",
                    );

                    let pre_pool_exp: [Vec<f32>; 2] = pre_exp.state.try_into().unwrap();
                    let pre_pool_abs: [Vec<f32>; 2] = pre_abs.state.try_into().unwrap();
                    let x_dec = oracle::random(2 * WIDTH, 505);
                    let pos_dec = [4, 4];
                    let write_dec = [slot_of(0, 4), slot_of(1, 4)];
                    let dec_exp = eval_mla_step(
                        &fx,
                        &p,
                        Some(false),
                        StepEval {
                            dims: (2, 1, cap),
                            x: &x_dec,
                            pos: &pos_dec,
                            state: &pre_pool_exp,
                            paged: Some((pool_slots, &table, &write_dec)),
                            select,
                        },
                    );
                    let dec_abs = eval_mla_step(
                        &fx,
                        &p,
                        Some(true),
                        StepEval {
                            dims: (2, 1, cap),
                            x: &x_dec,
                            pos: &pos_dec,
                            state: &pre_pool_abs,
                            paged: Some((pool_slots, &table, &write_dec)),
                            select,
                        },
                    );
                    assert_close(
                        &dec_abs.out,
                        &dec_exp.out,
                        1e-5,
                        "paged decode absorbed vs expanded",
                    );

                    let dec_pool_exp: [Vec<f32>; 2] = dec_exp.state.try_into().unwrap();
                    let dec_pool_abs: [Vec<f32>; 2] = dec_abs.state.try_into().unwrap();
                    let x_ver = oracle::random(2 * 3 * WIDTH, 606);
                    let pos_ver = [5, 6, 7, 5, 6, 7];
                    let write_ver: Vec<i32> = (0..2)
                        .flat_map(|r| (5..8).map(move |t| slot_of(r, t)))
                        .collect();
                    let ver_exp = eval_mla_step(
                        &fx,
                        &p,
                        Some(false),
                        StepEval {
                            dims: (2, 3, cap),
                            x: &x_ver,
                            pos: &pos_ver,
                            state: &dec_pool_exp,
                            paged: Some((pool_slots, &table, &write_ver)),
                            select,
                        },
                    );
                    let ver_abs = eval_mla_step(
                        &fx,
                        &p,
                        Some(true),
                        StepEval {
                            dims: (2, 3, cap),
                            x: &x_ver,
                            pos: &pos_ver,
                            state: &dec_pool_abs,
                            paged: Some((pool_slots, &table, &write_ver)),
                            select,
                        },
                    );
                    assert_close(
                        &ver_abs.out,
                        &ver_exp.out,
                        1e-5,
                        "paged verify absorbed vs expanded",
                    );
                }
            }
        }

        // Refuses a selector paired with a plain (non-low-rank) query in both modes.
        let fx_plain = fixture(None, KvForm::Fused);
        let p_plain = params(None, KvForm::Fused);
        let w_plain = weights(&fx_plain, &p_plain);
        for mode in [false, true] {
            let b = Builder::for_tests();
            let step = Step::new(&b, step_shape(1, CAP, LogitRows::All)).unwrap();
            let xs = b.constant("x", TensorType::f32(vec![1, 1, WIDTH])).unwrap();
            let err = mla_mode(
                &b,
                &step,
                (0, mode),
                xs,
                &w_plain,
                &p_plain,
                Some(&odd_slot_selector),
            )
            .unwrap_err();
            assert!(
                matches!(
                    err,
                    TraceError::Wiring(WiringError::SelectorWithoutLowRankQuery)
                ),
                "mode={mode}: {err:?}"
            );
        }
    }

    /// A packed (`Q8_0`) `kv_b_proj` handle in `KvForm::Fused` cannot be sliced across `nope`/`v_dim`,
    /// so `MlaWeights` marks `!can_absorb()` and decode stays on the latent-expansion `PackedContraction`
    /// path without any unclaimed `PackedDequant` escape.
    #[test]
    fn packed_fused_kv_b_proj_stays_on_packed_contraction_in_decode() {
        use poot_graph_ir::OpKind;
        use poot_graph_plan::{
            CompileLimits, CompileOptions, Target, WeightFormats, bind_packed_weights, compile,
        };
        use poot_quant::WeightFormat;
        use poot_target::{AmdArch, Backend};
        use poot_test_util::device_caps::default_caps_for;

        const PACKED_RANK: usize = 32;
        const DECODE_CAP: usize = 16;

        let rope = RopeParams::new(ROPE, THETA, &RopeFlavor::Plain)
            .unwrap()
            .interleaved();
        let p = MlaParams::new(
            MlaDims {
                heads: HEADS,
                kv_rank: PACKED_RANK,
                q_rank: Some(Q_RANK),
                nope: NOPE,
                rope_dim: ROPE,
                v_dim: V,
            },
            NormParams::new(EPS).unwrap(),
            rope,
            SCALE,
            KvForm::Fused,
        )
        .unwrap();
        assert!(
            should_absorb(&p, 1, DECODE_CAP),
            "MAC crossover alone would absorb; only packed format keeps expansion"
        );

        let mut fx = Fx::new(41);
        fx.f32(mla_id(MlaRole::QA), &[Q_RANK, WIDTH]);
        fx.set(mla_id(MlaRole::QANorm), &[Q_RANK], vec![1.1, 0.9, 1.05]);
        fx.bf16(mla_id(MlaRole::QB), &[HEADS * QK, Q_RANK]);
        fx.f32(mla_id(MlaRole::KvA), &[PACKED_RANK + ROPE, WIDTH]);
        fx.set(
            mla_id(MlaRole::KvANorm),
            &[PACKED_RANK],
            vec![1.0; PACKED_RANK],
        );
        fx.f32(attn_id(AttnRole::O), &[WIDTH, HEADS * V]);
        let payload = poot_quant::test_support::packed::random_payload(
            WeightFormat::Q8_0,
            [HEADS * (NOPE + V), PACKED_RANK],
            73,
        );
        fx.packed(mla_id(MlaRole::KvB), payload);

        let map = fx.map();
        let w = MlaWeights::new(&map, 0, WIDTH, &p).unwrap();
        assert!(!w.kv_up.can_absorb());

        let b = Builder::for_tests();
        let step = Step::new(&b, step_shape(1, DECODE_CAP, LogitRows::All)).unwrap();
        let xs = b.constant("x", TensorType::f32(vec![1, 1, WIDTH])).unwrap();
        let y = mla(&b, &step, 0, xs, &w, &p, None).unwrap();
        let g = step.finish(b, y).unwrap();
        let bound = bind_packed_weights(&g, &WeightFormats::from_weight_map(&map)).unwrap();

        for backend in [
            Backend::SpirvVulkan,
            Backend::AmdGcn(AmdArch::gfx1151()),
            Backend::Nvptx,
        ] {
            let target = Target::Gpu {
                backend,
                caps: default_caps_for(backend),
            };
            let program = compile(
                &bound,
                &target,
                &CompileOptions::new(CompileLimits::STANDARD),
            )
            .expect("packed kv_b_proj decode compiles cleanly");
            assert!(
                program
                    .graph()
                    .eqns()
                    .iter()
                    .any(|e| matches!(e.op, OpKind::PackedContraction { .. })),
                "{backend:?}: packed kv_b_proj must be claimed by PackedContraction"
            );
        }

        // Oracle evaluation of the packed decode step matches the decoded dense F32 weight.
        let mut dense_fx = fx.clone();
        dense_fx.set(
            mla_id(MlaRole::KvB),
            &[HEADS * (NOPE + V), PACKED_RANK],
            fx.values(mla_id(MlaRole::KvB)),
        );
        let x = inputs(1);
        let pos = [3i32];
        let ids = [0i32];
        let c_init = oracle::random(DECODE_CAP * PACKED_RANK, 81);
        let pe_init = oracle::random(DECODE_CAP * ROPE, 82);
        let states: Vec<&[f32]> = vec![&c_init, &pe_init];
        let (got_packed, _) = fx.eval(
            &bound,
            &[("x", &x)],
            &[(Slot::Token, &ids), (Slot::Pos, &pos)],
            &states,
        );
        let dense_w = MlaWeights::new(&dense_fx.map(), 0, WIDTH, &p).unwrap();
        assert!(dense_w.kv_up.can_absorb());
        let b2 = Builder::for_tests();
        let step2 = Step::new(&b2, step_shape(1, DECODE_CAP, LogitRows::All)).unwrap();
        let xs2 = b2
            .constant("x", TensorType::f32(vec![1, 1, WIDTH]))
            .unwrap();
        let y2 = mla(&b2, &step2, 0, xs2, &dense_w, &p, None).unwrap();
        let g2 = step2.finish(b2, y2).unwrap();
        let (got_dense_absorbed, _) = dense_fx.eval(
            &g2,
            &[("x", &x)],
            &[(Slot::Token, &ids), (Slot::Pos, &pos)],
            &states,
        );
        assert_close(
            &got_packed,
            &got_dense_absorbed,
            1e-5,
            "packed Q8_0 expansion vs decoded F32 absorbed decode",
        );
    }

    /// Structural MAC crossover and real DeepSeek-V2-Lite (`heads = 16`) / DeepSeek-V3 (`heads = 128`)
    /// compilation across all four reference GPU targets (`wgpu`, `Vulkan`, `ROCm`, `PTX`): absorbed
    /// decode and short verify windows fuse into `OpKind::Attention` with `KeyLayout::Split { shared_dim: 64 }`,
    /// `dk = 576, dv = 512, n_rep = 1`, `MaskOperand::Causal`, and eliminate the `[rows, heads, capacity, ..]`
    /// expanded K/V activations.
    #[test]
    fn structural_crossover_and_real_deepseek_dimensions_compile_on_all_gpu_targets() {
        use std::num::NonZeroUsize;

        use poot_graph_ir::{KeyLayout, MaskOperand, OpKind};
        use poot_graph_plan::{CompileLimits, CompileOptions, Target, compile};
        use poot_target::{AmdArch, Backend};
        use poot_test_util::device_caps::{default_caps_for, vulkan_rdna3_igpu, wgpu_rdna3_igpu};

        use crate::model::{KV_BLOCK, KvLayout, StepShape};

        const REAL_RANK: usize = 512;
        const REAL_NOPE: usize = 128;
        const REAL_ROPE: usize = 64;
        const REAL_V: usize = 128;
        const REAL_CAP: usize = 4096;

        let rope = RopeParams::new(REAL_ROPE, THETA, &RopeFlavor::Plain)
            .unwrap()
            .interleaved();
        let make_params = |heads: usize, q_rank: Option<usize>, kv: KvForm| {
            MlaParams::new(
                MlaDims {
                    heads,
                    kv_rank: REAL_RANK,
                    q_rank,
                    nope: REAL_NOPE,
                    rope_dim: REAL_ROPE,
                    v_dim: REAL_V,
                },
                NormParams::new(EPS).unwrap(),
                rope,
                0.135,
                kv,
            )
            .unwrap()
        };

        let p_v3 = make_params(128, Some(1536), KvForm::Fused);
        // Decode (`t = 1`) and short speculative verify windows (`t <= 128`) absorb at `cap = 4096`.
        for t in [1, 4, 16, 64, 128] {
            assert!(should_absorb(&p_v3, t, REAL_CAP), "t={t} at cap={REAL_CAP}");
        }
        // Long prefill chunks (`t >= 256` at `cap = 4096`) and full-capacity prefills (`t == cap`) expand.
        for (t, cap) in [
            (256, REAL_CAP),
            (512, REAL_CAP),
            (4, 4),
            (512, 512),
            (REAL_CAP, REAL_CAP),
        ] {
            assert!(!should_absorb(&p_v3, t, cap), "t={t} at cap={cap}");
        }

        let targets = [
            (
                "wgpu",
                Target::Gpu {
                    backend: Backend::SpirvVulkan,
                    caps: wgpu_rdna3_igpu(),
                },
            ),
            (
                "vulkan",
                Target::Gpu {
                    backend: Backend::SpirvVulkan,
                    caps: vulkan_rdna3_igpu(),
                },
            ),
            (
                "rocm",
                Target::Gpu {
                    backend: Backend::AmdGcn(AmdArch::gfx1151()),
                    caps: default_caps_for(Backend::AmdGcn(AmdArch::gfx1151())),
                },
            ),
            (
                "nvptx",
                Target::Gpu {
                    backend: Backend::Nvptx,
                    caps: default_caps_for(Backend::Nvptx),
                },
            ),
        ];

        // Compile real DeepSeek-V2-Lite (`heads = 16, width = 2048`) and DeepSeek-V3 (`heads = 128,
        // width = 7168`) MLA decode and 4-token verify steps across Fused & Split, contiguous & paged.
        for (label, heads, width, q_rank, kv, paged, tokens) in [
            (
                "v2_lite_fused_decode",
                16,
                2048,
                None,
                KvForm::Fused,
                false,
                1,
            ),
            (
                "v2_lite_split_decode",
                16,
                2048,
                None,
                KvForm::Split,
                false,
                1,
            ),
            (
                "v2_lite_paged_decode",
                16,
                2048,
                None,
                KvForm::Fused,
                true,
                1,
            ),
            ("v2_lite_verify4", 16, 2048, None, KvForm::Fused, false, 4),
            (
                "v3_fused_decode",
                128,
                7168,
                Some(1536),
                KvForm::Fused,
                false,
                1,
            ),
            (
                "v3_split_decode",
                128,
                7168,
                Some(1536),
                KvForm::Split,
                false,
                1,
            ),
        ] {
            let p = make_params(heads, q_rank, kv);
            let mut shapes = vec![
                (mla_id(MlaRole::KvA), vec![REAL_RANK + REAL_ROPE, width]),
                (mla_id(MlaRole::KvANorm), vec![REAL_RANK]),
                (attn_id(AttnRole::O), vec![width, heads * REAL_V]),
            ];
            match q_rank {
                Some(r) => {
                    shapes.push((mla_id(MlaRole::QA), vec![r, width]));
                    shapes.push((mla_id(MlaRole::QANorm), vec![r]));
                    shapes.push((
                        mla_id(MlaRole::QB),
                        vec![heads * (REAL_NOPE + REAL_ROPE), r],
                    ));
                }
                None => {
                    shapes.push((
                        attn_id(AttnRole::Q),
                        vec![heads * (REAL_NOPE + REAL_ROPE), width],
                    ));
                }
            }
            match kv {
                KvForm::Fused => shapes.push((
                    mla_id(MlaRole::KvB),
                    vec![heads * (REAL_NOPE + REAL_V), REAL_RANK],
                )),
                KvForm::Split => {
                    shapes.push((mla_id(MlaRole::KB), vec![heads, REAL_RANK, REAL_NOPE]));
                    shapes.push((mla_id(MlaRole::VB), vec![heads, REAL_V, REAL_RANK]));
                }
            }
            let (store, map) = {
                use poot_quant::weights::{DenseWeight, WeightEntry, WeightKey, WeightStore};
                use poot_tensor::DType;
                use poot_weights::WeightView;

                let mut sb = WeightStore::builder();
                for (id, shape) in &shapes {
                    let bytes = shape.iter().product::<usize>() * 2;
                    let entry = WeightEntry::Dense(
                        DenseWeight::try_new(DType::BF16, shape.clone(), vec![0u8; bytes].into())
                            .unwrap(),
                    );
                    sb.insert(id.const_name(), entry).unwrap();
                }
                let store = sb.build();
                let mut mb = WeightMap::builder(&store);
                for (id, _) in &shapes {
                    mb.map(*id, WeightView::Stored(WeightKey::new(id.const_name())))
                        .unwrap();
                }
                let map = mb.build();
                (store, map)
            };
            let _ = store;
            let w = MlaWeights::new(&map, 0, width, &p).unwrap();

            let kv_layout = if paged {
                KvLayout::Paged {
                    pool_slots: NonZeroUsize::new(REAL_CAP + KV_BLOCK.get()).unwrap(),
                    seqs: NonZeroUsize::MIN,
                }
            } else {
                KvLayout::Contiguous
            };
            let step_shape_val = StepShape::new(
                NonZeroUsize::MIN,
                NonZeroUsize::new(tokens).unwrap(),
                NonZeroUsize::new(REAL_CAP).unwrap(),
            )
            .with_kv(kv_layout)
            .with_logits(LogitRows::All);

            let trace_mode = |absorb: bool| {
                let b = Builder::for_tests();
                let step = Step::new(&b, step_shape_val).unwrap();
                let xs = b
                    .constant("x", TensorType::f32(vec![1, tokens, width]))
                    .unwrap();
                let y = mla_mode(&b, &step, (0, absorb), xs, &w, &p, None).unwrap();
                step.finish(b, y).unwrap()
            };
            let g_abs = trace_mode(true);
            let g_exp = trace_mode(false);

            for (target_name, target) in &targets {
                let prog_abs = compile(
                    &g_abs,
                    target,
                    &CompileOptions::new(CompileLimits::STANDARD),
                )
                .unwrap_or_else(|e| panic!("{label} on {target_name}: {e}"));

                let cg = prog_abs.graph();
                let attn_eqns: Vec<_> = cg
                    .eqns()
                    .iter()
                    .filter_map(|e| match &e.op {
                        OpKind::Attention(attrs) => Some((e, attrs)),
                        _ => None,
                    })
                    .collect();
                assert_eq!(
                    attn_eqns.len(),
                    1,
                    "{label} on {target_name}: expected one fused Attention op"
                );
                let (attn_eqn, attrs) = attn_eqns[0];
                assert_eq!(attrs.n_rep, 1, "{label} on {target_name}");
                assert_eq!(
                    attrs.key,
                    KeyLayout::Split {
                        shared_dim: REAL_ROPE
                    },
                    "{label} on {target_name}"
                );
                assert_eq!(
                    attrs.mask,
                    MaskOperand::Causal { window: None },
                    "{label} on {target_name}"
                );
                let q_id = match attn_eqn.inputs[0] {
                    poot_graph_ir::Atom::Value(id) => id,
                    _ => unreachable!(),
                };
                let v_id = match attn_eqn.inputs[2] {
                    poot_graph_ir::Atom::Value(id) => id,
                    _ => unreachable!(),
                };
                assert_eq!(
                    cg.aval(q_id).shape,
                    vec![1, 1, tokens * heads, REAL_RANK + REAL_ROPE],
                    "{label} on {target_name}: absorbed query shape"
                );
                assert_eq!(
                    cg.aval(v_id).shape[3],
                    REAL_RANK,
                    "{label} on {target_name}: absorbed value reads kv_rank latent"
                );
                // No per-head expanded `[1, heads, capacity, ..]` activation exists in absorbed MLA.
                assert!(
                    cg.values().ids().all(|id| {
                        let s = &cg.aval(id).shape;
                        !(s.len() == 4 && s[1] == heads && s[2] >= REAL_CAP)
                    }),
                    "{label} on {target_name}: absorbed graph must not allocate per-head expanded K/V"
                );

                if tokens == 1 && !paged {
                    // At `L = 4096`, absorbed decode allocates strictly less workspace than
                    // latent-expansion decode in both `KvForm::Fused` and `KvForm::Split`.
                    let prog_exp = compile(
                        &g_exp,
                        target,
                        &CompileOptions::new(CompileLimits::STANDARD),
                    )
                    .unwrap_or_else(|e| panic!("{label} expanded on {target_name}: {e}"));
                    let arena_bytes =
                        |prog: &poot_graph_plan::Program| prog.buffer_plan().arena_bytes();
                    assert!(
                        arena_bytes(&prog_abs) * 4 < arena_bytes(&prog_exp),
                        "{label} on {target_name}: absorbed arena {} vs expanded {}",
                        arena_bytes(&prog_abs),
                        arena_bytes(&prog_exp)
                    );
                }
            }
        }
    }
}
