//! Streaming `Scan` optimizations: GQA `q`/`k` head-repeat folding and split-state output.
//!
//! 1. **GQA `q`/`k` repeat fold**: when `OpKind::Scan` (`DeltaRule` or `Kda`) reads `q` and `k`
//!    expanded from `[1, H_k, L, W]` to `[1, H, L, W]` by either `ops::repeat_kv` (`Grouped`) or
//!    `ops::repeat_kv_tiled` (`Tiled`), fold the repeat into [`ScanAttrs::qk_repeat`] so the scan
//!    kernel indexes `h / rep` or `h % H_k` directly and eliminates both `Broadcast` copies.
//! 2. **Split-state fold**: when a streaming `OpKind::Scan` (`ScanOutput::Packed`) is consumed
//!    only by `Slice { axis: 2, start: 0, end: L }` (`y`) and
//!    `Slice { axis: 2, start: L, end: L + state_rows }` (`s_out`), rewrite the scan to
//!    [`ScanOutput::SplitY`] with `s_out` emitted as `SideOutput(0)`, eliminating the non-contiguous
//!    trailing state slice copy.

use std::collections::{HashMap, HashSet};

use poot_graph_ir::{
    Atom, EditError, Eqn, Graph, MatmulPrecision, OpKind, ScanFamily, ScanOutput, ScanQkRepeat,
    Storage, TensorType, ValueId, ValueMeta, ValueTable,
};
use poot_target::DeviceCaps;
use poot_tensor::DType;

/// Rewrite eligible streaming `OpKind::Scan` equations to fold GQA `q`/`k` repeats and split `y` /
/// `s_out` outputs. Leaves chunked `DeltaRule` prefill scans (`len >= DELTA_CHUNK_SIZE` under
/// `Narrow` on matrix-unit devices) packed so the chunked matrix-unit pipeline still applies.
pub(crate) fn optimize_scans(
    g: &Graph,
    caps: &DeviceCaps,
    precision: MatmulPrecision,
) -> Result<Graph, EditError> {
    let mut producers: ValueTable<Option<usize>> = ValueTable::filled(g.values().len(), None);
    let mut consumers: ValueTable<Vec<usize>> = ValueTable::filled(g.values().len(), Vec::new());
    for (idx, eqn) in g.eqns().iter().enumerate() {
        producers[eqn.out] = Some(idx);
        for operand in &eqn.inputs {
            if let Atom::Value(v) = operand {
                consumers[*v].push(idx);
            }
        }
    }
    let pinned: HashSet<ValueId> = g.liveness_roots().collect();

    let mut edit = g.edit();
    let mut changed = false;
    let mut eqns = g.eqns().to_vec();
    let mut dropped: HashSet<usize> = HashSet::new();
    let mut extra_before: HashMap<usize, Vec<Eqn>> = HashMap::new();
    let mut remap: HashMap<ValueId, ValueId> = HashMap::new();

    for idx in 0..g.eqns().len() {
        let OpKind::Scan(mut attrs) = eqns[idx].op else {
            continue;
        };
        let in_types: Vec<TensorType> = eqns[idx]
            .inputs
            .iter()
            .map(|a| match a {
                Atom::Value(v) => g.aval(*v).clone(),
                Atom::Lit(s) => s.ty(),
            })
            .collect();
        let Ok(layout) = attrs.layout(&in_types) else {
            continue;
        };
        // Keep long DeltaRule scans under Narrow on matrix-unit devices in their standard packed
        // form so `planner::scan::chunked` can lower them to the 3-dispatch UT/WY pipeline.
        let chunked_eligible = attrs.family == ScanFamily::DeltaRule
            && layout.len >= poot_kernelgen::DELTA_CHUNK_SIZE
            && (32..=poot_kernelgen::DELTA_CHUNK_MAX_DIM).contains(&layout.width)
            && precision == MatmulPrecision::Narrow
            && caps.matrix_units.known().is_some();
        if chunked_eligible {
            continue;
        }

        // Fold 1: GQA q/k repeat into `ScanAttrs::qk_repeat`.
        if matches!(attrs.family, ScanFamily::DeltaRule | ScanFamily::Kda)
            && attrs.qk_repeat == ScanQkRepeat::None
            && let (Atom::Value(q_id), Atom::Value(k_id)) =
                (eqns[idx].inputs[0], eqns[idx].inputs[1])
            && let Some((q_src, q_rep)) =
                peel_qk_repeat(g, &producers, q_id, layout.heads, layout.len, layout.width)
            && let Some((k_src, k_rep)) =
                peel_qk_repeat(g, &producers, k_id, layout.heads, layout.len, layout.width)
            && q_rep == k_rep
        {
            let h_k = layout.heads / q_rep.factor();
            let target_shape = vec![1, h_k, layout.len, layout.width];
            let q_val = ensure_shape(
                g,
                &mut edit,
                &mut extra_before,
                idx,
                q_src,
                &target_shape,
                eqns[idx].layer,
            );
            let k_val = ensure_shape(
                g,
                &mut edit,
                &mut extra_before,
                idx,
                k_src,
                &target_shape,
                eqns[idx].layer,
            );
            attrs.qk_repeat = q_rep;
            eqns[idx].op = OpKind::Scan(attrs);
            eqns[idx].inputs[0] = Atom::Value(q_val);
            eqns[idx].inputs[1] = Atom::Value(k_val);
            changed = true;
        }

        // Fold 2: Split packed `[1, H, L + S, W]` into primary `y [1, H, L, W]` + `SideOutput(0)`
        // `s_out [1, H, S, W]`.
        let scan_out = eqns[idx].out;
        if attrs.output != ScanOutput::Packed || pinned.contains(&scan_out) {
            continue;
        }
        let readers = &consumers[scan_out];
        if readers.is_empty() {
            continue;
        }
        let mut y_slices = Vec::new();
        let mut s_slices = Vec::new();
        let mut all_matching_slices = true;
        for &reader_idx in readers {
            match eqns[reader_idx].op {
                OpKind::Slice {
                    axis: 2,
                    start: 0,
                    end,
                } if end == layout.len => y_slices.push(reader_idx),
                OpKind::Slice {
                    axis: 2,
                    start,
                    end,
                } if start == layout.len && end == layout.len + layout.state_rows => {
                    s_slices.push(reader_idx);
                }
                _ => {
                    all_matching_slices = false;
                    break;
                }
            }
        }
        if !all_matching_slices || s_slices.is_empty() {
            continue;
        }
        let y_out = if let Some(&first_y) = y_slices.first() {
            let out = eqns[first_y].out;
            dropped.insert(first_y);
            for &dup_y in &y_slices[1..] {
                remap.insert(eqns[dup_y].out, out);
                dropped.insert(dup_y);
            }
            out
        } else {
            edit.push_value(ValueMeta::new(
                TensorType::f32(layout.y_shape()),
                Storage::Device,
                None,
            ))
        };
        let state_ty = TensorType::f32(layout.state_shape());
        let first_s = s_slices[0];
        let s_out = eqns[first_s].out;
        eqns[first_s] = Eqn {
            op: OpKind::SideOutput {
                index: 0,
                ty: state_ty,
            },
            inputs: vec![Atom::Value(y_out)],
            out: s_out,
            layer: eqns[idx].layer,
        };
        for &dup_s in &s_slices[1..] {
            remap.insert(eqns[dup_s].out, s_out);
            dropped.insert(dup_s);
        }
        attrs.output = ScanOutput::SplitY;
        eqns[idx].op = OpKind::Scan(attrs);
        eqns[idx].out = y_out;
        changed = true;
    }

    if !changed {
        return Ok(g.clone());
    }

    let mut final_eqns =
        Vec::with_capacity(eqns.len() + extra_before.values().map(Vec::len).sum::<usize>());
    for (idx, mut eqn) in eqns.into_iter().enumerate() {
        if let Some(prefix) = extra_before.remove(&idx) {
            final_eqns.extend(prefix);
        }
        if dropped.contains(&idx) {
            continue;
        }
        if !remap.is_empty() {
            for operand in &mut eqn.inputs {
                if let Atom::Value(v) = operand
                    && let Some(&to) = remap.get(v)
                {
                    *v = to;
                }
            }
        }
        final_eqns.push(eqn);
    }
    edit.set_eqns(final_eqns);
    if !remap.is_empty() {
        edit.remap_results(|v| remap.get(&v).copied().unwrap_or(v));
    }
    edit.commit()
}

/// Ensure `val` has shape `target_shape`, inserting a 0-cost `Reshape` before equation `at` only
/// when `val`'s shape differs (e.g., when an earlier `collapse_reshape_chains` merged two reshapes).
fn ensure_shape(
    g: &Graph,
    edit: &mut poot_graph_ir::GraphEdit,
    extra_before: &mut HashMap<usize, Vec<Eqn>>,
    at: usize,
    val: ValueId,
    target_shape: &[usize],
    layer: Option<poot_graph_ir::LayerIndex>,
) -> ValueId {
    if g.aval(val).shape == target_shape {
        return val;
    }
    let reshaped = edit.push_value(ValueMeta::new(
        TensorType::f32(target_shape.to_vec()),
        Storage::Device,
        None,
    ));
    extra_before.entry(at).or_default().push(Eqn {
        op: OpKind::Reshape {
            shape: target_shape.to_vec(),
        },
        inputs: vec![Atom::Value(val)],
        out: reshaped,
        layer,
    });
    reshaped
}

/// Match `val` as either `ops::repeat_kv` (`Grouped`) or `ops::repeat_kv_tiled` (`Tiled`) producing
/// `[1, h, l, w]` from an underlying `[1, h_k, l, w]` (or element-count-equivalent reshape source).
fn peel_qk_repeat(
    g: &Graph,
    producers: &ValueTable<Option<usize>>,
    val: ValueId,
    h: usize,
    l: usize,
    w: usize,
) -> Option<(ValueId, ScanQkRepeat)> {
    let reshape_out = &g.eqns()[producers[val]?];
    let (OpKind::Reshape { shape }, [Atom::Value(bc_id)]) =
        (&reshape_out.op, reshape_out.inputs.as_slice())
    else {
        return None;
    };
    if shape.as_slice() != [1, h, l, w] {
        return None;
    }
    let bc_eqn = &g.eqns()[producers[*bc_id]?];
    let (OpKind::Broadcast { shape: bc_shape }, [Atom::Value(pre_id)]) =
        (&bc_eqn.op, bc_eqn.inputs.as_slice())
    else {
        return None;
    };
    let pre_shape = &g.aval(*pre_id).shape;
    let &[1, d1, d2, bl, bw] = bc_shape.as_slice() else {
        return None;
    };
    if bl != l || bw != w {
        return None;
    }
    let (h_k, repeat) = if pre_shape.as_slice() == [1, d1, 1, l, w] && d2 >= 2 && d1 * d2 == h {
        (d1, ScanQkRepeat::Grouped(d2))
    } else if pre_shape.as_slice() == [1, 1, d2, l, w] && d1 >= 2 && d1 * d2 == h {
        (d2, ScanQkRepeat::Tiled(d1))
    } else {
        return None;
    };
    let src = match producers[*pre_id].map(|i| &g.eqns()[i]) {
        Some(Eqn {
            op: OpKind::Reshape { .. },
            inputs,
            ..
        }) => match inputs.as_slice() {
            [Atom::Value(src)] => *src,
            _ => *pre_id,
        },
        _ => *pre_id,
    };
    let src_ty = g.aval(src);
    if src_ty.dtype != DType::F32 || src_ty.numel() != h_k * l * w {
        return None;
    }
    Some((src, repeat))
}
