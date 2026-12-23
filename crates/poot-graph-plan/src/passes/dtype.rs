use super::{Atom, EditError, Eqn, Graph, HashMap, HashSet, OpKind, ValueId, dce, with_eqns};
use poot_graph_ir::ValueTable;

/// A `Transpose` is a pure data no-op (the row-major flat buffer is unchanged) iff its non-unit input dims
/// keep their relative order under the permutation - only size-1 axes are shuffled. Then `transpose(perm)`
/// equals `reshape(out_shape)`. The common case is decode (seq == 1): the attention reshapes like
/// `[1,H,1,D] -> [1,1,H,D]` move no data but otherwise emit a full copy dispatch.
pub(crate) fn transpose_is_noop(in_shape: &[usize], perm: &[usize]) -> bool {
    let mut last: Option<usize> = None;
    for &p in perm {
        if in_shape[p] > 1 {
            if let Some(l) = last
                && p < l
            {
                return false;
            }
            last = Some(p);
        }
    }
    true
}

/// Collapse chains of `Reshape`s: `reshape(reshape(x))` is `reshape(x)`, since both only reinterpret the
/// same contiguous element sequence, so only the final shape matters. Each reshape's input is rewritten
/// past any producing reshape(s) to the earliest equivalent source, then the dead reshapes are DCE'd.
/// Shape- and value-preserving.
///
/// Fires after [`elide_noop_transposes`]: at seq 1 the attention `reshape -> transpose -> ...` for q/k/v
/// (and the `transpose -> reshape` on the output) becomes `reshape -> reshape` once the no-op transpose
/// is a reshape, in every layer. Reshapes are free buffer aliases, so this removes no dispatches; it
/// cuts node count, and so the per-token host capture/plan work, on the launch-bound decode path.
pub(crate) fn collapse_reshape_chains(g: &Graph) -> Result<Graph, EditError> {
    let mut producer: ValueTable<Option<usize>> = ValueTable::filled(g.values().len(), None);
    for (i, e) in g.eqns().iter().enumerate() {
        producer[e.out] = Some(i);
    }
    let pinned: HashSet<ValueId> = g.pinned_values().collect();
    let is_reshape = |i: usize| matches!(g.eqns()[i].op, OpKind::Reshape { .. });
    let mut alias_of: HashMap<ValueId, ValueId> = HashMap::new();
    let mut eqns: Vec<Eqn> = Vec::with_capacity(g.eqns().len());
    for e in g.eqns() {
        if !matches!(e.op, OpKind::Reshape { .. }) {
            let mut rewritten = e.clone();
            for operand in &mut rewritten.inputs {
                if let Atom::Value(v) = operand
                    && let Some(&root) = alias_of.get(v)
                {
                    *v = root;
                }
            }
            eqns.push(rewritten);
            continue;
        }
        let Atom::Value(orig) = e.inputs[0] else {
            eqns.push(e.clone());
            continue;
        };
        // Chase through producing reshapes to the earliest equivalent source operand.
        let mut src = e.inputs[0];
        let mut cur = orig;
        loop {
            match producer[cur] {
                Some(p) if is_reshape(p) => {
                    src = g.eqns()[p].inputs[0];
                    match src {
                        Atom::Value(v) => cur = v,
                        Atom::Lit(_) => break,
                    }
                }
                _ => break,
            }
        }
        if matches!(src, Atom::Value(s) if s == orig) {
            // Explicit 1-step Reshape (no producing reshape skipped): preserve intact so
            // user-traced identity Reshape serial-reduction barriers survive.
            eqns.push(e.clone());
            continue;
        }
        if let Atom::Value(src_id) = src
            && !pinned.contains(&e.out)
            && g.aval(src_id) == g.aval(e.out)
        {
            // Synthetic round-trip identity Reshape (S1 -> S2 -> S1): elide and alias
            // downstream reads straight to `src_id`.
            alias_of.insert(e.out, src_id);
            continue;
        }
        eqns.push(Eqn {
            inputs: vec![src],
            ..e.clone()
        });
    }
    dce(&with_eqns(g, eqns)?)
}

/// Rewrite data-no-op `Transpose`s to `Reshape`s. A `Reshape` plans as a free buffer alias (no
/// dispatch) where a `Transpose` is a Compute dispatch, so this cuts launch overhead on the
/// launch-bound wgpu decode (the seq-1 attention transposes move no data). Shape- and
/// value-preserving, so it composes anywhere.
pub(crate) fn elide_noop_transposes(g: &Graph) -> Result<Graph, EditError> {
    let eqns: Vec<Eqn> = g
        .eqns()
        .iter()
        .map(|e| {
            if let OpKind::Transpose { perm } = &e.op
                && let Atom::Value(v) = e.inputs[0]
                && transpose_is_noop(&g.aval(v).shape, perm)
            {
                return Eqn {
                    op: OpKind::Reshape {
                        shape: g.aval(e.out).shape.clone(),
                    },
                    ..e.clone()
                };
            }
            e.clone()
        })
        .collect();
    with_eqns(g, eqns)
}
