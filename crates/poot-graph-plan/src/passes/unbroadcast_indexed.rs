//! `unbroadcast_indexed_activations` (POOT-1782, POOT-1783): fold repeated-row activation
//! broadcasts directly into indexed contractions (`OpKind::IndexedMatMul` and
//! `OpKind::PackedContraction { rows: ContractionRows::Indexed { .. }, .. }`).
//!
//! Routed MoE models trace `token_rows = reshape(broadcast(reshape(x, [T, 1, K]), [T, R, K]), [T * R, K])`.
//! For `T > 1`, `[T, R]` with strides `[K, 0]` cannot fold into one affine stride, so `compute_views`
//! materializes a `T * R * K` broadcast buffer and blocks `x` from narrowing to `F16`. Rebinding the
//! contraction's activation operand to `[T, K]` with `ExpertRows::PerRowRepeated { divisor: R }` lets
//! `dce` drop the materialized broadcast and lets `check_f16_ranges` and `store_narrowed_activations`
//! see the compact `[T, K]` activation directly.

use super::{Atom, EditError, Eqn, Graph, HashMap, HashSet, OpKind, Storage, ValueId, ValueMeta};
use poot_graph_ir::{ContractionRows, ExpertRows, TensorType};

/// Matched repeated-row broadcast chain feeding an indexed contraction's `[T * R, K]` activation.
struct MatchedRepeat {
    /// Underlying source value with numel `T * K` (already shaped `[T, K]` when an existing unpinned
    /// reshape along the chain has that shape).
    source: ValueId,
    /// Underlying activation row count `T >= 1`.
    act_rows: usize,
    /// Repeat factor `R >= 2` (`M = T * R`).
    divisor: usize,
    /// Contraction depth `K >= 1`.
    k: usize,
}

/// Rebind any per-row indexed contraction whose activation is an unpinned repeated-row
/// `Reshape`/`Broadcast` chain `[.., T, 1, K] -> [.., T, R, K] -> [T * R, K]` (`R >= 2`) to read
/// `[T, K]` directly with `ExpertRows::PerRowRepeated { divisor: R }`.
///
/// Leaves single-token (`T == 1`) `PackedContraction(Indexed)` chains untouched so the existing
/// zero-copy `[0, 1]` broadcast view (`broadcast_activation`) and `SiblingContraction(PackedIndexed)`
/// decode SwiGLU fusion keep applying unchanged.
pub(crate) fn unbroadcast_indexed_activations(g: &Graph) -> Result<Graph, EditError> {
    let pinned: HashSet<ValueId> = g.pinned_values().collect();
    let producer: HashMap<ValueId, usize> = g
        .eqns()
        .iter()
        .enumerate()
        .map(|(idx, eqn)| (eqn.out, idx))
        .collect();

    let mut rewrites: Vec<(usize, MatchedRepeat)> = Vec::new();
    for (idx, eqn) in g.eqns().iter().enumerate() {
        let is_packed = match &eqn.op {
            OpKind::IndexedMatMul {
                rows: ExpertRows::PerRow,
                ..
            } => false,
            OpKind::PackedContraction {
                rows:
                    ContractionRows::Indexed {
                        rows: ExpertRows::PerRow,
                        ..
                    },
                ..
            } => true,
            _ => continue,
        };
        let Some(Atom::Value(act_id)) = eqn.inputs.first().copied() else {
            continue;
        };
        let Some(matched) = match_repeated_rows(g, &producer, &pinned, act_id) else {
            continue;
        };
        // At T == 1, PackedContraction(Indexed) already elides Broadcast([1, R, K]) -> Reshape([R, K])
        // as a zero-copy stride-[0, 1] view feeding broadcast_activation GEMV and SiblingContraction.
        if is_packed && matched.act_rows == 1 {
            continue;
        }
        rewrites.push((idx, matched));
    }

    if rewrites.is_empty() {
        return Ok(g.clone());
    }

    let mut edit = g.edit();
    let mut reshaped_cache: HashMap<(ValueId, usize, usize), ValueId> = HashMap::new();
    let mut inserts: Vec<(usize, Eqn)> = Vec::new();

    for (eqn_idx, matched) in rewrites {
        let act_val = if g.aval(matched.source).shape.as_slice() == [matched.act_rows, matched.k] {
            matched.source
        } else if let Some(&cached) =
            reshaped_cache.get(&(matched.source, matched.act_rows, matched.k))
        {
            cached
        } else {
            let dtype = g.aval(matched.source).dtype;
            let shape = vec![matched.act_rows, matched.k];
            let out = edit.push_value(ValueMeta::new(
                TensorType::new(shape.clone(), dtype),
                Storage::Device,
                None,
            ));
            inserts.push((
                eqn_idx,
                Eqn {
                    op: OpKind::Reshape { shape },
                    inputs: vec![Atom::Value(matched.source)],
                    out,
                    layer: g.eqns()[eqn_idx].layer,
                },
            ));
            reshaped_cache.insert((matched.source, matched.act_rows, matched.k), out);
            out
        };

        let eqn = edit.eqn_mut(eqn_idx);
        eqn.inputs[0] = Atom::Value(act_val);
        match &mut eqn.op {
            OpKind::IndexedMatMul { rows, .. }
            | OpKind::PackedContraction {
                rows: ContractionRows::Indexed { rows, .. },
                ..
            } => *rows = rows.with_divisor(matched.divisor),
            _ => unreachable!("rewrites only collect per-row indexed contractions"),
        }
    }

    // Insert new Reshape equations in descending index order so earlier indices stay valid.
    inserts.sort_by_key(|&(pos, _)| std::cmp::Reverse(pos));
    for (pos, eqn) in inserts {
        edit.insert_eqn(pos, eqn);
    }
    edit.commit()
}

/// Trace `act_id` (`[M, K]`, `M > 1`, `K >= 1`) backwards through unpinned `Reshape` equations to an
/// unpinned `Broadcast` that repeats each row of an underlying `[T, K]` source `R >= 2` times.
fn match_repeated_rows(
    g: &Graph,
    producer: &HashMap<ValueId, usize>,
    pinned: &HashSet<ValueId>,
    act_id: ValueId,
) -> Option<MatchedRepeat> {
    let &[m, k] = g.aval(act_id).shape.as_slice() else {
        return None;
    };
    if m <= 1 || k == 0 {
        return None;
    }

    let mut cur = act_id;
    while !pinned.contains(&cur) {
        let &eqn_idx = producer.get(&cur)?;
        let eqn = &g.eqns()[eqn_idx];
        match &eqn.op {
            OpKind::Reshape { .. } => {
                let [Atom::Value(src)] = eqn.inputs.as_slice() else {
                    return None;
                };
                cur = *src;
            }
            OpKind::Broadcast { shape: bc_shape } => {
                let [Atom::Value(bc_in)] = eqn.inputs.as_slice() else {
                    return None;
                };
                let (act_rows, divisor) =
                    match_row_repeat_broadcast(&g.aval(*bc_in).shape, bc_shape, m, k)?;
                let source = unwrap_source_for_2d(g, producer, pinned, *bc_in, act_rows, k);
                return Some(MatchedRepeat {
                    source,
                    act_rows,
                    divisor,
                    k,
                });
            }
            _ => return None,
        }
    }
    None
}

/// Check whether `Broadcast(src_shape -> bc_shape)` maps flat `(row, col)` in `[m, k]` to flat
/// `((row / divisor), col)` in `[act_rows, k]` with `act_rows >= 1`, `divisor >= 2`, and
/// `act_rows * divisor == m`.
fn match_row_repeat_broadcast(
    src_shape: &[usize],
    bc_shape: &[usize],
    m: usize,
    k: usize,
) -> Option<(usize, usize)> {
    let rank = bc_shape.len();
    if src_shape.len() > rank || rank == 0 {
        return None;
    }
    let bc_numel = bc_shape.iter().try_fold(1usize, |a, &d| a.checked_mul(d))?;
    if bc_numel != m.checked_mul(k)? {
        return None;
    }
    let pad = rank - src_shape.len();
    let aligned_src = |axis: usize| -> usize { if axis < pad { 1 } else { src_shape[axis - pad] } };

    let mut first_exp: Option<usize> = None;
    let mut last_exp: Option<usize> = None;
    for (axis, &dim) in bc_shape.iter().enumerate() {
        let src_dim = aligned_src(axis);
        if src_dim == dim {
            continue;
        }
        if src_dim != 1 || dim <= 1 {
            return None;
        }
        first_exp.get_or_insert(axis);
        last_exp = Some(axis);
    }
    let (b_start, b_end) = (first_exp?, last_exp? + 1);
    for (axis, &dim) in bc_shape.iter().enumerate().take(b_end).skip(b_start) {
        if dim > 1 && aligned_src(axis) != 1 {
            return None;
        }
    }
    let trailing = bc_shape[b_end..]
        .iter()
        .try_fold(1usize, |a, &d| a.checked_mul(d))?;
    if trailing != k {
        return None;
    }
    let divisor = bc_shape[b_start..b_end]
        .iter()
        .try_fold(1usize, |a, &d| a.checked_mul(d))?;
    if divisor < 2 {
        return None;
    }
    let act_rows = bc_shape[..b_start]
        .iter()
        .try_fold(1usize, |a, &d| a.checked_mul(d))?;
    if act_rows == 0 || act_rows.checked_mul(divisor)? != m {
        return None;
    }
    Some((act_rows, divisor))
}

/// Walk backwards through unpinned `Reshape` equations from `start`, stopping as soon as a value
/// already shaped `[act_rows, k]` is reached (reusing existing `[T, K]` aliases such as MoE's
/// `flat = reshape(x, [T, K])`) or when no further unpinned `Reshape` exists.
fn unwrap_source_for_2d(
    g: &Graph,
    producer: &HashMap<ValueId, usize>,
    pinned: &HashSet<ValueId>,
    start: ValueId,
    act_rows: usize,
    k: usize,
) -> ValueId {
    let mut cur = start;
    loop {
        if g.aval(cur).shape.as_slice() == [act_rows, k] || pinned.contains(&cur) {
            return cur;
        }
        let Some(&eqn_idx) = producer.get(&cur) else {
            return cur;
        };
        let eqn = &g.eqns()[eqn_idx];
        let OpKind::Reshape { .. } = &eqn.op else {
            return cur;
        };
        let [Atom::Value(prev)] = eqn.inputs.as_slice() else {
            return cur;
        };
        cur = *prev;
    }
}
