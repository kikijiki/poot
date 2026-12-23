use super::{
    Atom, ContractionHead, DType, EditError, ElementwiseBinOp, ElementwiseUnOp, Eqn, FusedOp,
    FusedOperand, FusedRegion, FusedStep, Graph, HashMap, HashSet, OpKind, RedOp, RowRegion,
    RowStep, Scalar, Storage, TensorType, ValueId, ValueMeta, collapse_reshape_chains, dce,
    elide_noop_transposes, with_eqns,
};
use poot_graph_ir::{ContractionRows, LaneId, LocalId, ValueTable};
/// The `f32` unaries the pointwise-fusion phase admits into a region. [`kernel_mapping::map_fused_op`]
/// (`poot-graph-plan`) must lower every one of these inside a fused region: legality here and the
/// kernel table are one contract (card 536b, R481-007), checked by
/// `kernel_mapping::tests::fused_region_kernel_table_covers_every_fusable_unary` against this same
/// list rather than a second hand-copied one.
pub(crate) const FUSABLE_FLOAT_UNARY_OPS: &[ElementwiseUnOp] = &[
    ElementwiseUnOp::Neg,
    ElementwiseUnOp::Exp,
    ElementwiseUnOp::Log,
    ElementwiseUnOp::Sqrt,
    ElementwiseUnOp::Recip,
    ElementwiseUnOp::Tanh,
    ElementwiseUnOp::Erf,
];

/// Is this op a pointwise step the fusion pass fuses? Binary and the float unaries `poot-kernelgen`
/// emits inside a fused region's body (the transcendentals `Exp`/`Log`/`Sqrt`/`Recip`/`Tanh`/`Erf`
/// and `Neg`); the activations are compositions over these, so swiglu and geglu fuse as plain chains.
/// Movement/contraction ops are never pointwise.
fn is_fusable(g: &Graph, eqn: &Eqn) -> bool {
    match &eqn.op {
        OpKind::Binary(_) => true,
        OpKind::Unary(u) if g.aval(eqn.out).dtype == DType::I32 => *u == ElementwiseUnOp::Not,
        OpKind::Unary(u) => FUSABLE_FLOAT_UNARY_OPS.contains(u),
        OpKind::Select => true,
        _ => false,
    }
}

pub(super) fn is_i32_pointwise(g: &Graph, eqn: &Eqn) -> bool {
    g.aval(eqn.out).dtype == DType::I32 && is_fusable(g, eqn)
}

fn to_fused_op(op: &OpKind) -> FusedOp {
    match op {
        OpKind::Binary(b) => FusedOp::Binary(*b),
        OpKind::Unary(u) => FusedOp::Unary(*u),
        OpKind::Select => FusedOp::Select,
        other => unreachable!("non-fusable op in a fused region: {}", other.name()),
    }
}

/// The pointwise equation `eqn` as a one-step [`FusedRegion`] and its leaves (its value operands, once
/// each, in first-encounter order), or `None` when it is no pointwise step. The region computes what the
/// equation computed: a later pass can extend it where a standalone equation has no room.
pub(super) fn lone_pointwise_region(g: &Graph, eqn: &Eqn) -> Option<(FusedRegion, Vec<ValueId>)> {
    if !is_fusable(g, eqn) {
        return None;
    }
    let mut leaves: Vec<ValueId> = Vec::new();
    let inputs = eqn
        .inputs
        .iter()
        .map(|operand| match operand {
            Atom::Value(value) => {
                let local = leaves
                    .iter()
                    .position(|leaf| leaf == value)
                    .unwrap_or_else(|| {
                        leaves.push(*value);
                        leaves.len() - 1
                    });
                FusedOperand::Local(LocalId::new(local))
            }
            Atom::Lit(scalar) => FusedOperand::Lit(*scalar),
        })
        .collect();
    let step = FusedStep {
        op: to_fused_op(&eqn.op),
        inputs,
    };
    let n_inputs = leaves.len();
    let region = FusedRegion {
        n_inputs,
        steps: vec![step],
        output: LocalId::new(n_inputs),
        pack: Vec::new(),
    };
    Some((region, leaves))
}

/// Disjoint-set over eqn indices (the fusion grouping). Path-compressing find, union-by-min so the
/// representative is the lowest (earliest, topo-first) eqn index.
struct DisjointSet {
    parent: Vec<usize>,
}
impl DisjointSet {
    fn new(n: usize) -> Self {
        DisjointSet {
            parent: (0..n).collect(),
        }
    }
    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            self.parent[x] = self.parent[self.parent[x]]; // path halving
            x = self.parent[x];
        }
        x
    }
    fn union(&mut self, a: usize, b: usize) {
        let (ra, rb) = (self.find(a), self.find(b));
        if ra != rb {
            // keep the smaller index as representative (deterministic, topo-first).
            let (lo, hi) = (ra.min(rb), ra.max(rb));
            self.parent[hi] = lo;
        }
    }
}

/// If `eqn` is a last-axis, keepdim reduction (the shape the row synthesizer handles), its op.
fn row_reduce_op(g: &Graph, eqn: &Eqn) -> Option<poot_graph_ir::RedOp> {
    if let OpKind::Reduce { op, axis, keepdim } = &eqn.op {
        let in_rank = match eqn.inputs.first() {
            Some(Atom::Value(v)) => g.aval(*v).rank(),
            _ => return None,
        };
        if *keepdim && *axis + 1 == in_rank {
            return Some(*op);
        }
    }
    None
}

/// A candidate for row-wise (reduction-rooted) fusion: a pointwise op or a last-axis keepdim reduce.
/// Exact I32 stays out of this phase: I32 reduction is rejected at inference, and I32 row-fusion is not
/// part of the pointwise-DAG fusion contract. `Select` stays out too: its condition is an I32 leaf, and a
/// row kernel reads float lanes only, so a select ends a row region and joins a pointwise one.
fn is_row_candidate(g: &Graph, eqn: &Eqn) -> bool {
    (is_fusable(g, eqn) && g.aval(eqn.out).dtype != DType::I32 && !matches!(eqn.op, OpKind::Select))
        || row_reduce_op(g, eqn).is_some()
}

/// `shape` fits a row-region signature `(L, N)`: it is `L ++ [N]` (a row) or `L ++ [1]` (a per-row scalar).
fn row_fits(shape: &[usize], l: &[usize], n: usize) -> bool {
    shape.len() == l.len() + 1
        && &shape[..l.len()] == l
        && (shape[l.len()] == n || shape[l.len()] == 1)
}

/// Which row regions [`fuse`] forms (POOT-1456). A region with side outputs, or with a per-row scalar result, is
/// one kernel writing several values, or one value per row; a target whose row kernels bind one row-width output
/// (an AIE core's shape ABI) is fused without them, so its planner is never handed a region the single-output
/// grouping would have planned and the pass revert would then take apart whole.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum RowOutputs {
    /// Side outputs and per-row scalar results: a GPU target's row kernel writes any number of either.
    Multiple,
    /// One row-width output per region, from single-use values only.
    Single,
}

/// The root of a pointwise region: the one member whose output no member reads, its escaping value.
fn pointwise_root(g: &Graph, members: &[usize]) -> usize {
    let consumed_internally = |out: ValueId| -> bool {
        members.iter().any(|&m| {
            g.eqns()[m]
                .inputs
                .iter()
                .any(|o| matches!(o, Atom::Value(v) if *v == out))
        })
    };
    *members
        .iter()
        .find(|&&m| !consumed_internally(g.eqns()[m].out))
        .expect("a fused region has exactly one escaping (root) output")
}

/// The members of one row region, in program order, and the `(leading dims L, N)` signature every member's
/// value fits (a row `L ++ [N]` or a per-row scalar `L ++ [1]`).
struct RowGroup {
    members: Vec<usize>,
    lead: Vec<usize>,
    cols: usize,
}

impl RowGroup {
    /// The last member: where the region's equation sits, and its result.
    fn last(&self) -> usize {
        *self
            .members
            .last()
            .expect("a row group has at least two members")
    }

    /// Whether the region can sit at the group's last member and write every value read outside it (POOT-1456):
    /// each such read comes after that member, and only the last member's value may be pinned (a graph output or
    /// carried state is the region's result, never a side output).
    fn is_legal(
        &self,
        g: &Graph,
        readers: &ValueTable<Vec<usize>>,
        pinned: &HashSet<ValueId>,
    ) -> bool {
        let last = self.last();
        let members: HashSet<usize> = self.members.iter().copied().collect();
        self.members.iter().all(|&m| {
            let out = g.eqns()[m].out;
            (m == last || !pinned.contains(&out))
                && readers[out]
                    .iter()
                    .all(|reader| members.contains(reader) || *reader > last)
        })
    }
}

/// Group the row candidates `within` into row regions: union two candidates over a value `joins` admits when
/// one `(L, N)` signature, seeded from a last-axis reduction, covers both ends; grown to a fixpoint. The groups
/// of two or more members that hold a reduction, in program order of their last member.
fn row_groups_of(
    g: &Graph,
    producer: &ValueTable<Option<usize>>,
    joins: impl Fn(ValueId) -> bool,
    within: impl Fn(usize) -> bool,
) -> Vec<RowGroup> {
    let n_eqns = g.eqns().len();
    let candidate = |e: usize| within(e) && is_row_candidate(g, &g.eqns()[e]);
    let mut ds = DisjointSet::new(n_eqns);
    let mut sig: HashMap<usize, (Vec<usize>, usize)> = HashMap::new();
    for (e, eqn) in g.eqns().iter().enumerate() {
        if within(e)
            && row_reduce_op(g, eqn).is_some()
            && let Some(Atom::Value(v)) = eqn.inputs.first()
        {
            let s = &g.aval(*v).shape;
            let k = s.len();
            sig.insert(e, (s[..k - 1].to_vec(), s[k - 1]));
        }
    }
    // grow to a fixpoint: an edge joins two candidates when a consistent signature covers both ends.
    loop {
        let mut changed = false;
        for (e, eqn) in g.eqns().iter().enumerate() {
            if !candidate(e) {
                continue;
            }
            for o in &eqn.inputs {
                let Atom::Value(v) = o else { continue };
                if !joins(*v) {
                    continue;
                }
                let Some(pe) = producer[*v] else { continue };
                if !candidate(pe) {
                    continue;
                }
                let (re, rp) = (ds.find(e), ds.find(pe));
                if re == rp {
                    continue;
                }
                let sg = match (sig.get(&re), sig.get(&rp)) {
                    (Some(a), Some(b)) if a == b => Some(a.clone()),
                    (Some(_), Some(_)) => None, // conflicting signatures: do not merge
                    (Some(a), None) | (None, Some(a)) => Some(a.clone()),
                    (None, None) => None,
                };
                let Some((l, n)) = sg else { continue };
                if row_fits(&g.aval(eqn.out).shape, &l, n) && row_fits(&g.aval(*v).shape, &l, n) {
                    ds.union(e, pe);
                    sig.insert(ds.find(e), (l, n));
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    // collect row components (those with a signature, i.e. containing a reduce), members in program order.
    let mut groups: HashMap<usize, Vec<usize>> = HashMap::new();
    for e in 0..n_eqns {
        if candidate(e) {
            let r = ds.find(e);
            if sig.contains_key(&r) {
                groups.entry(r).or_default().push(e);
            }
        }
    }
    let mut groups: Vec<RowGroup> = groups
        .into_iter()
        .filter(|(_, members)| members.len() >= 2)
        .map(|(rep, members)| RowGroup {
            members,
            lead: sig[&rep].0.clone(),
            cols: sig[&rep].1,
        })
        .collect();
    groups.sort_by_key(RowGroup::last);
    groups
}

/// Whether merging components `re` and `rp` preserves [`RowGroup::is_legal`]: every non-last
/// member of `re U rp` is unpinned, and every reader of every member either lies in `re U rp` or
/// sits strictly after `last = max(re U rp)`.
#[expect(
    clippy::too_many_arguments,
    reason = "internal legality check over disjoint-set component tables"
)]
fn merged_row_group_is_legal(
    g: &Graph,
    readers: &ValueTable<Vec<usize>>,
    pinned: &HashSet<ValueId>,
    ds: &mut DisjointSet,
    members_of: &[Vec<usize>],
    max_member: &[usize],
    re: usize,
    rp: usize,
) -> bool {
    let last = max_member[re].max(max_member[rp]);
    for &m in members_of[re].iter().chain(members_of[rp].iter()) {
        let out = g.eqns()[m].out;
        if m != last && pinned.contains(&out) {
            return false;
        }
        for &reader in &readers[out] {
            if reader <= last {
                let rr = ds.find(reader);
                if rr != re && rr != rp {
                    return false;
                }
            }
        }
    }
    true
}

/// Group row candidates into legal multi-output row regions under [`RowOutputs::Multiple`]
/// (POOT-1456, POOT-1784).
///
/// 1. Form single-use connected components seeded from last-axis keepdim reductions (each such
///    component is a single-sink tree and is automatically legal).
/// 2. Grow components to a fixpoint over unpinned shared edges `(pe -> e)` only when both ends
///    fit one `(L, N)` signature AND the merged component satisfies [`merged_row_group_is_legal`].
///
/// Checking legality before committing each shared-edge union keeps multi-layer residual streams
/// (where `sum_k` feeds both the next layer's norm and the later `sum_{k+1}` across intervening
/// contractions) from collapsing into one illegal cyclic component: each local `residual/inject`
/// fuses cleanly into the immediately following norm with `SideOutput`, while cross-layer edges
/// spanning non-candidate ops stay separate.
fn row_groups_multiple(
    g: &Graph,
    producer: &ValueTable<Option<usize>>,
    readers: &ValueTable<Vec<usize>>,
    pinned: &HashSet<ValueId>,
    single_use: impl Fn(ValueId) -> bool,
) -> Vec<RowGroup> {
    let n_eqns = g.eqns().len();
    let candidate = |e: usize| is_row_candidate(g, &g.eqns()[e]);
    let mut ds = DisjointSet::new(n_eqns);
    let mut members_of: Vec<Vec<usize>> = (0..n_eqns).map(|e| vec![e]).collect();
    let mut max_member: Vec<usize> = (0..n_eqns).collect();
    let mut sig: HashMap<usize, (Vec<usize>, usize)> = HashMap::new();
    for (e, eqn) in g.eqns().iter().enumerate() {
        if row_reduce_op(g, eqn).is_some()
            && let Some(Atom::Value(v)) = eqn.inputs.first()
        {
            let s = &g.aval(*v).shape;
            let k = s.len();
            sig.insert(e, (s[..k - 1].to_vec(), s[k - 1]));
        }
    }

    let merge = |ds: &mut DisjointSet,
                 members_of: &mut [Vec<usize>],
                 max_member: &mut [usize],
                 sig: &mut HashMap<usize, (Vec<usize>, usize)>,
                 re: usize,
                 rp: usize,
                 s: (Vec<usize>, usize)| {
        ds.union(re, rp);
        let root = ds.find(re);
        let other = if root == re { rp } else { re };
        let moved = std::mem::take(&mut members_of[other]);
        members_of[root].extend(moved);
        max_member[root] = max_member[re].max(max_member[rp]);
        sig.remove(&other);
        sig.insert(root, s);
    };

    // Stage 1: single-use connected row-candidate components (always legal single-sink trees).
    loop {
        let mut changed = false;
        for (e, eqn) in g.eqns().iter().enumerate() {
            if !candidate(e) {
                continue;
            }
            for o in &eqn.inputs {
                let Atom::Value(v) = o else { continue };
                if !single_use(*v) {
                    continue;
                }
                let Some(pe) = producer[*v] else { continue };
                if !candidate(pe) {
                    continue;
                }
                let (re, rp) = (ds.find(e), ds.find(pe));
                if re == rp {
                    continue;
                }
                let sg = match (sig.get(&re), sig.get(&rp)) {
                    (Some(a), Some(b)) if a == b => Some(a.clone()),
                    (Some(_), Some(_)) => None,
                    (Some(a), None) | (None, Some(a)) => Some(a.clone()),
                    (None, None) => None,
                };
                let Some((l, n)) = sg else { continue };
                if row_fits(&g.aval(eqn.out).shape, &l, n) && row_fits(&g.aval(*v).shape, &l, n) {
                    merge(
                        &mut ds,
                        &mut members_of,
                        &mut max_member,
                        &mut sig,
                        re,
                        rp,
                        (l, n),
                    );
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    // Stage 2: legality-checked multi-output unions over unpinned shared edges.
    loop {
        let mut changed = false;
        for (e, eqn) in g.eqns().iter().enumerate() {
            if !candidate(e) {
                continue;
            }
            for o in &eqn.inputs {
                let Atom::Value(v) = o else { continue };
                if pinned.contains(v) {
                    continue;
                }
                let Some(pe) = producer[*v] else { continue };
                if !candidate(pe) {
                    continue;
                }
                let (re, rp) = (ds.find(e), ds.find(pe));
                if re == rp {
                    continue;
                }
                let sg = match (sig.get(&re), sig.get(&rp)) {
                    (Some(a), Some(b)) if a == b => Some(a.clone()),
                    (Some(_), Some(_)) => None,
                    (Some(a), None) | (None, Some(a)) => Some(a.clone()),
                    (None, None) => None,
                };
                let Some((l, n)) = sg else { continue };
                if row_fits(&g.aval(eqn.out).shape, &l, n)
                    && row_fits(&g.aval(*v).shape, &l, n)
                    && merged_row_group_is_legal(
                        g,
                        readers,
                        pinned,
                        &mut ds,
                        &members_of,
                        &max_member,
                        re,
                        rp,
                    )
                {
                    merge(
                        &mut ds,
                        &mut members_of,
                        &mut max_member,
                        &mut sig,
                        re,
                        rp,
                        (l, n),
                    );
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    let mut groups: Vec<RowGroup> = Vec::new();
    for (rep, (lead, cols)) in sig {
        if ds.find(rep) != rep {
            continue;
        }
        let mut members = std::mem::take(&mut members_of[rep]);
        if members.len() < 2 {
            continue;
        }
        members.sort_unstable();
        let group = RowGroup {
            members,
            lead,
            cols,
        };
        debug_assert!(
            group.is_legal(g, readers, pinned),
            "row_groups_multiple must emit only legal RowGroups"
        );
        groups.push(group);
    }
    groups.sort_by_key(RowGroup::last);
    groups
}

/// The leaf/local layout of a fused region: the external value-operand leaves in first-encounter order, and the
/// outer-`ValueId` -> region-local map (leaves `0..n_inputs`, then each member's output). Shared by pointwise
/// and row-wise region building.
fn region_layout(
    g: &Graph,
    members: &[usize],
    producer: &ValueTable<Option<usize>>,
) -> (Vec<ValueId>, HashMap<ValueId, LocalId>) {
    let member_set: HashSet<usize> = members.iter().copied().collect();
    let mut local_of: HashMap<ValueId, LocalId> = HashMap::new();
    let mut leaves: Vec<ValueId> = Vec::new();
    for &m in members {
        for o in &g.eqns()[m].inputs {
            if let Atom::Value(v) = o {
                let internal = producer[*v].is_some_and(|p| member_set.contains(&p));
                if !internal && !local_of.contains_key(v) {
                    local_of.insert(*v, LocalId::new(leaves.len()));
                    leaves.push(*v);
                }
            }
        }
    }
    let n_inputs = leaves.len();
    for (s, &m) in members.iter().enumerate() {
        local_of.insert(g.eqns()[m].out, LocalId::new(n_inputs + s));
    }
    (leaves, local_of)
}

/// Map an outer operand to a region operand, given the local map.
fn to_region_operand(o: &Atom, local_of: &HashMap<ValueId, LocalId>) -> FusedOperand {
    match o {
        Atom::Value(v) => FusedOperand::Local(local_of[v]),
        Atom::Lit(s) => FusedOperand::Lit(*s),
    }
}

fn i32_unit_last_slice(
    g: &Graph,
    producer: &ValueTable<Option<usize>>,
    value: ValueId,
) -> Option<(usize, ValueId, LaneId)> {
    let eqn_idx = producer[value]?;
    let OpKind::Slice { axis, start, end } = g.eqns()[eqn_idx].op else {
        return None;
    };
    if end != start + 1 || g.aval(value).dtype != DType::I32 {
        return None;
    }
    let out_shape = &g.aval(value).shape;
    if out_shape.last() != Some(&1) || axis + 1 != out_shape.len() {
        return None;
    }
    let Atom::Value(parent) = g.eqns()[eqn_idx].inputs.first()? else {
        return None;
    };
    let parent_ty = g.aval(*parent);
    if parent_ty.dtype != DType::I32
        || parent_ty.shape.len() != out_shape.len()
        || parent_ty.shape.last().copied().unwrap_or(0) <= start
    {
        return None;
    }
    Some((eqn_idx, *parent, LaneId::new(start)))
}

fn i32_region_leaves(
    g: &Graph,
    members: &[usize],
    producer: &ValueTable<Option<usize>>,
    consumers: &ValueTable<Vec<usize>>,
    pinned: &HashSet<ValueId>,
) -> (Vec<ValueId>, HashMap<ValueId, FusedOperand>, Vec<usize>) {
    let member_set: HashSet<usize> = members.iter().copied().collect();
    let mut leaves: Vec<ValueId> = Vec::new();
    let mut leaf_index: HashMap<ValueId, usize> = HashMap::new();
    let mut operand_of: HashMap<ValueId, FusedOperand> = HashMap::new();
    let mut slice_eqns: Vec<usize> = Vec::new();
    for &member in members {
        for operand in &g.eqns()[member].inputs {
            let Atom::Value(value) = operand else {
                continue;
            };
            let internal = producer[*value].is_some_and(|p| member_set.contains(&p));
            if internal || operand_of.contains_key(value) {
                continue;
            }
            if let Some(&input) = leaf_index.get(value) {
                operand_of.insert(*value, FusedOperand::Local(LocalId::new(input)));
                continue;
            }
            if let Some((slice_eqn, parent, lane)) = i32_unit_last_slice(g, producer, *value) {
                let input = *leaf_index.entry(parent).or_insert_with(|| {
                    let index = leaves.len();
                    leaves.push(parent);
                    index
                });
                operand_of.insert(
                    *value,
                    FusedOperand::PackLane {
                        input: LocalId::new(input),
                        lane,
                    },
                );
                slice_eqns.push(slice_eqn);
                continue;
            }
            let input = leaves.len();
            leaf_index.insert(*value, input);
            leaves.push(*value);
            operand_of.insert(*value, FusedOperand::Local(LocalId::new(input)));
        }
    }
    let n_inputs = leaves.len();
    for (step, &member) in members.iter().enumerate() {
        operand_of.insert(
            g.eqns()[member].out,
            FusedOperand::Local(LocalId::new(n_inputs + step)),
        );
    }
    let absorbed_slices = slice_eqns
        .into_iter()
        .filter(|&slice_eqn| {
            let out = g.eqns()[slice_eqn].out;
            !pinned.contains(&out)
                && consumers[out]
                    .iter()
                    .all(|&consumer| member_set.contains(&consumer))
        })
        .collect();
    (leaves, operand_of, absorbed_slices)
}

fn to_i32_region_operand(o: &Atom, operand_of: &HashMap<ValueId, FusedOperand>) -> FusedOperand {
    match o {
        Atom::Value(v) => operand_of[v],
        Atom::Lit(s) => FusedOperand::Lit(*s),
    }
}

fn broadcasts_to(src: &[usize], dst: &[usize]) -> bool {
    src.len() <= dst.len()
        && src
            .iter()
            .rev()
            .zip(dst.iter().rev())
            .all(|(&s, &d)| s == d || s == 1)
}

mod shape_align;
use shape_align::{
    align_equal_numel_pointwise_shapes, canonicalize_keepdim_false_reduces,
    fold_unit_axis_sum_reduces, pull_pointwise_across_equal_numel_views, shape_numel,
};

/// Automatic fusion (G5): group connected eqns into regions and replace each region (>= 2
/// eqns) with one fused eqn carrying the recipe, so the executor synthesizes a single kernel instead of
/// one kernel + a global round-trip per primitive. Two region kinds: reduction-rooted [`OpKind::FusedRow`]
/// (one-pass RMSNorm / fused softmax: last-axis reductions plus their pointwise feed and epilogue) and
/// pure-pointwise [`OpKind::Fused`]. Row regions are formed first; the pointwise pass takes what is left.
///
/// Legality (before any cost model, graph-architecture.md section 8): a producer P fuses into a
/// consumer only when P's output is used exactly once and is not a graph output / cache value, or
/// (pointwise regions) when every use of it is inside the one region it joins.
/// Pointwise regions additionally require equal output shapes; row regions require all member shapes to
/// fit one `(leading dims, N)` signature (rows `[.,N]` and per-row scalars `[.,1]`). The graph output
/// and the KV-cache state aliases are preserved: a region's escaping value reuses the root eqn's
/// `ValueId`, so downstream references stay valid.
///
/// Exact-I32 equations fuse too (card 533): an I32 pointwise chain becomes an [`OpKind::Fused`] region
/// whose steps stay in `Ge`/`GeU`/`Sub`/`Add`/`Mul`, `Not` and `Select`, and whose packed
/// last-axis concat is carried by the region's `pack`. The exact-I32 evaluator has a `Fused` arm for
/// exactly that subset (`poot-eval/src/exact_i32.rs`), so the region is supported rather than dropped.
///
/// `rows` says which row regions form (POOT-1456): under [`RowOutputs::Multiple`] a region takes in a value read
/// outside it too (a side output, named by an [`OpKind::SideOutput`] after the region) and may end in a per-row
/// scalar; under [`RowOutputs::Single`] it takes in single-use values only and ends in a row-width value.
pub(crate) fn fuse(g: &Graph, rows: RowOutputs) -> Result<Graph, EditError> {
    // First turn data-no-op transposes into (free) reshapes so they cost no dispatch on the launch-bound
    // decode; the fusion grouping below treats both as movement boundaries, so this only removes launches.
    // Then collapse the reshape chains that elision exposes (seq-1 attention q/k/v), shrinking the graph.
    let pre = collapse_reshape_chains(&elide_noop_transposes(g)?)?;
    let g = &if rows == RowOutputs::Multiple {
        let folded = fold_unit_axis_sum_reduces(&pre)?;
        let aligned = align_equal_numel_pointwise_shapes(&folded)?;
        let canon = collapse_reshape_chains(&canonicalize_keepdim_false_reduces(&aligned)?)?;
        align_equal_numel_pointwise_shapes(&canon)?
    } else {
        pre
    };
    let n_vals = g.values().len();
    let n_eqns = g.eqns().len();

    let mut producer: ValueTable<Option<usize>> = ValueTable::filled(n_vals, None);
    let mut uses: ValueTable<usize> = ValueTable::filled(n_vals, 0);
    for (e, eqn) in g.eqns().iter().enumerate() {
        producer[eqn.out] = Some(e);
        for o in &eqn.inputs {
            if let Atom::Value(v) = o {
                uses[*v] += 1;
            }
        }
    }
    let pinned: HashSet<ValueId> = g.pinned_values().collect();
    // a producer P fuses into a consumer over value v iff v is used exactly once and not pinned.
    let single_use = |v: ValueId| uses[v] == 1 && !pinned.contains(&v);

    let mut fused_at: HashMap<usize, Eqn> = HashMap::new(); // root eqn idx -> replacement eqn
    let mut absorbed: HashSet<usize> = HashSet::new(); // non-root members dropped
    let mut claimed: HashSet<usize> = HashSet::new(); // every eqn in some region (excluded from later phases)

    // --- Phase A: row-wise (reduction-rooted) regions ------------------------------------------------
    // Every read of each value, by reading equation.
    let mut readers: ValueTable<Vec<usize>> = ValueTable::filled(n_vals, Vec::new());
    for (e, eqn) in g.eqns().iter().enumerate() {
        for o in &eqn.inputs {
            if let Atom::Value(v) = o {
                readers[*v].push(e);
            }
        }
    }
    // A row region may absorb a producer whose value is also read outside it (POOT-1456): the value becomes a
    // side output the region's kernel writes too. The region's equation sits at its last member, so a grouping is
    // legal only when every outside read of a member comes after that member: then no outside equation lies on a
    // path between two members (the reachability rule of XLA's multi-output fusion). A group that is not falls
    // back to the single-use grouping of its equations, whose one escaping value is its last member.
    let row_groups: Vec<RowGroup> = match rows {
        RowOutputs::Multiple => row_groups_multiple(g, &producer, &readers, &pinned, single_use),
        // One row-width output per region: single-use edges, and no region whose result is a per-row scalar.
        RowOutputs::Single => row_groups_of(g, &producer, single_use, |_| true)
            .into_iter()
            .filter(|group| {
                g.aval(g.eqns()[group.last()].out)
                    .shape
                    .get(group.lead.len())
                    == Some(&group.cols)
            })
            .collect(),
    };
    // The side output projections of each region, by the region's equation index: emitted right after it.
    let mut projections: HashMap<usize, Vec<Eqn>> = HashMap::new();
    for group in &row_groups {
        let members = &group.members;
        let member_set: HashSet<usize> = members.iter().copied().collect();
        let root = group.last();
        let (leaves, local_of) = region_layout(g, members, &producer);
        // The members read outside the region besides its result, in program order: its side outputs.
        let sides: Vec<usize> = members
            .iter()
            .copied()
            .filter(|&m| {
                m != root
                    && readers[g.eqns()[m].out]
                        .iter()
                        .any(|reader| !member_set.contains(reader))
            })
            .collect();
        let steps: Vec<RowStep> = members
            .iter()
            .map(|&m| {
                let eqn = &g.eqns()[m];
                if let Some(op) = row_reduce_op(g, eqn) {
                    RowStep::Reduce {
                        op,
                        input: to_region_operand(&eqn.inputs[0], &local_of),
                    }
                } else {
                    RowStep::Pointwise {
                        op: to_fused_op(&eqn.op),
                        inputs: eqn
                            .inputs
                            .iter()
                            .map(|o| to_region_operand(o, &local_of))
                            .collect(),
                    }
                }
            })
            .collect();
        let result = g.eqns()[root].out;
        let region = RowRegion {
            n_inputs: leaves.len(),
            axis: group.lead.len(),
            steps,
            output: local_of[&result],
            side_outputs: sides.iter().map(|&m| local_of[&g.eqns()[m].out]).collect(),
        };
        fused_at.insert(
            root,
            Eqn {
                op: OpKind::FusedRow(region),
                inputs: leaves.into_iter().map(Atom::Value).collect(),
                out: result,
                layer: g.eqns()[root].layer,
            },
        );
        // Each side output keeps its value id, now defined by its projection of the region's result. The projection
        // is the region's, so it carries the region's layer: a region may take in the previous layer's residual.
        projections.insert(
            root,
            sides
                .iter()
                .enumerate()
                .map(|(index, &m)| Eqn {
                    op: OpKind::SideOutput {
                        index,
                        ty: g.aval(g.eqns()[m].out).clone(),
                    },
                    inputs: vec![Atom::Value(result)],
                    out: g.eqns()[m].out,
                    layer: g.eqns()[root].layer,
                })
                .collect(),
        );
        for &m in members {
            claimed.insert(m);
            if m != root {
                absorbed.insert(m);
            }
        }
    }

    // --- Phase B: f32 pointwise regions -------------------------------------------------------------
    let f32_pointwise = |e: usize| {
        is_fusable(g, &g.eqns()[e])
            && !claimed.contains(&e)
            && g.aval(g.eqns()[e].out).dtype != DType::I32
    };
    let mut dp = DisjointSet::new(n_eqns);
    for (e, eqn) in g.eqns().iter().enumerate() {
        if !is_fusable(g, eqn) || claimed.contains(&e) || g.aval(eqn.out).dtype == DType::I32 {
            continue;
        }
        let e_shape = &g.aval(eqn.out).shape;
        for o in &eqn.inputs {
            let Atom::Value(v) = o else { continue };
            let Some(pe) = producer[*v] else { continue };
            if is_fusable(g, &g.eqns()[pe])
                && g.aval(g.eqns()[pe].out).dtype != DType::I32
                && !claimed.contains(&pe)
                && single_use(*v)
                && &g.aval(*v).shape == e_shape
            {
                dp.union(pe, e);
            }
        }
    }
    // A producer read more than once fuses too when every read is by a member of one region (a diamond:
    // the activation compositions read their input twice, `x / (1 + exp(-x))`). Its value then never
    // escapes the region, so legality is the single-use rule's: no outside reader, no pinned value.
    loop {
        let mut changed = false;
        for pe in (0..n_eqns).filter(|&pe| f32_pointwise(pe)) {
            let v = g.eqns()[pe].out;
            if uses[v] < 2 || pinned.contains(&v) {
                continue;
            }
            let group = dp.find(readers[v][0]);
            if dp.find(pe) != group
                && readers[v].iter().all(|&r| {
                    f32_pointwise(r)
                        && g.aval(g.eqns()[r].out).shape == g.aval(v).shape
                        && dp.find(r) == group
                })
            {
                dp.union(pe, group);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let mut pw_groups: HashMap<usize, Vec<usize>> = HashMap::new();
    for e in 0..n_eqns {
        if f32_pointwise(e) {
            pw_groups.entry(dp.find(e)).or_default().push(e);
        }
    }
    for members in pw_groups.values() {
        if members.len() < 2 {
            continue;
        }
        let root = pointwise_root(g, members);
        let (leaves, local_of) = region_layout(g, members, &producer);
        let steps: Vec<FusedStep> = members
            .iter()
            .map(|&m| FusedStep {
                op: to_fused_op(&g.eqns()[m].op),
                inputs: g.eqns()[m]
                    .inputs
                    .iter()
                    .map(|o| to_region_operand(o, &local_of))
                    .collect(),
            })
            .collect();
        let region = FusedRegion {
            n_inputs: leaves.len(),
            steps,
            output: local_of[&g.eqns()[root].out],
            pack: Vec::new(),
        };
        fused_at.insert(
            root,
            Eqn {
                op: OpKind::Fused(region),
                inputs: leaves.into_iter().map(Atom::Value).collect(),
                out: g.eqns()[root].out,
                layer: g.eqns()[root].layer,
            },
        );
        for &m in members {
            if m != root {
                absorbed.insert(m);
            }
        }
    }

    fuse_i32_pack_concat(g, &producer, &pinned, &mut fused_at, &mut absorbed);
    fuse_closed_i32_pointwise(g, &producer, &pinned, &mut fused_at, &mut absorbed);

    // rebuild the eqn list in order: a root emits its fused eqn and then a row region's side output
    // projections, an absorbed member is dropped, the rest pass through.
    let mut eqns: Vec<Eqn> = Vec::with_capacity(n_eqns);
    for (e, eqn) in g.eqns().iter().enumerate() {
        if let Some(fe) = fused_at.remove(&e) {
            eqns.push(fe);
            eqns.extend(projections.remove(&e).into_iter().flatten());
        } else if !absorbed.contains(&e) {
            eqns.push(eqn.clone());
        }
    }

    let phase_ab = with_eqns(g, eqns)?;
    inline_broadcast_fused_producers(&phase_ab)
}

/// Maximum broadcast expansion ratio (`numel(consumer) / numel(producer)`) admitted when inlining
/// a smaller float pointwise producer into its single downstream broadcast consumer.
const MAX_BROADCAST_INLINE_RATIO: usize = 8;
/// Maximum recomputed producer work (`prod_steps * ratio`) for broadcast producer inlining.
const MAX_BROADCAST_INLINE_WORK: usize = 64;
/// Maximum total steps in a merged float pointwise region after broadcast producer inlining.
const MAX_BROADCAST_INLINE_STEPS: usize = 128;
/// Launch-boundary traffic equivalent in bytes used to compare boundary savings against extra
/// broadcast leaf reads.
const LAUNCH_BOUNDARY_EQUIV_BYTES: usize = 64 * 1024;

fn f32_pointwise_region(g: &Graph, eqn: &Eqn) -> Option<(FusedRegion, Vec<Atom>)> {
    if g.aval(eqn.out).dtype != DType::F32 {
        return None;
    }
    match &eqn.op {
        OpKind::Fused(region) => {
            let has_pack_lane = region.steps.iter().any(|step| {
                step.inputs
                    .iter()
                    .any(|o| matches!(o, FusedOperand::PackLane { .. }))
            });
            if !region.pack.is_empty() || region.narrowed_output().is_some() || has_pack_lane {
                return None;
            }
            Some((region.clone(), eqn.inputs.clone()))
        }
        _ => {
            let (region, leaves) = lone_pointwise_region(g, eqn)?;
            Some((region, leaves.into_iter().map(Atom::Value).collect()))
        }
    }
}

fn merge_broadcast_regions(
    prod_reg: &FusedRegion,
    prod_leaves: &[Atom],
    cons_reg: &FusedRegion,
    cons_leaves: &[Atom],
    slot: usize,
) -> (FusedRegion, Vec<Atom>) {
    let mut leaves: Vec<Atom> = Vec::with_capacity(cons_leaves.len() + prod_leaves.len());
    let mut cons_local: Vec<usize> = Vec::with_capacity(cons_leaves.len());
    for (index, leaf) in cons_leaves.iter().enumerate() {
        if index == slot {
            cons_local.push(usize::MAX);
        } else {
            cons_local.push(leaves.len());
            leaves.push(*leaf);
        }
    }
    let mut prod_local: Vec<usize> = Vec::with_capacity(prod_leaves.len());
    for leaf in prod_leaves {
        let at = leaves
            .iter()
            .position(|other| matches!((other, leaf), (Atom::Value(a), Atom::Value(b)) if a == b))
            .unwrap_or_else(|| {
                leaves.push(*leaf);
                leaves.len() - 1
            });
        prod_local.push(at);
    }
    let n_inputs = leaves.len();
    let prod_step = |local: LocalId| {
        let i = local.index();
        LocalId::new(if i < prod_reg.n_inputs {
            prod_local[i]
        } else {
            n_inputs + (i - prod_reg.n_inputs)
        })
    };
    let prod_end = n_inputs + prod_reg.steps.len();
    let cons_step = |local: LocalId| {
        let i = local.index();
        if i == slot {
            prod_step(prod_reg.output)
        } else if i < cons_reg.n_inputs {
            LocalId::new(cons_local[i])
        } else {
            LocalId::new(prod_end + (i - cons_reg.n_inputs))
        }
    };
    let remap = |operand: &FusedOperand, map_local: &dyn Fn(LocalId) -> LocalId| match operand {
        FusedOperand::Local(l) => FusedOperand::Local(map_local(*l)),
        other => *other,
    };
    let mut steps: Vec<FusedStep> = Vec::with_capacity(prod_reg.steps.len() + cons_reg.steps.len());
    steps.extend(prod_reg.steps.iter().map(|step| FusedStep {
        op: step.op,
        inputs: step.inputs.iter().map(|o| remap(o, &prod_step)).collect(),
    }));
    steps.extend(cons_reg.steps.iter().map(|step| FusedStep {
        op: step.op,
        inputs: step.inputs.iter().map(|o| remap(o, &cons_step)).collect(),
    }));
    let region = FusedRegion {
        n_inputs,
        steps,
        output: cons_step(cons_reg.output),
        pack: Vec::new(),
    };
    (region, leaves)
}

/// Inline small-factor broadcast float pointwise producers into their single downstream float
/// pointwise consumer (`OpKind::Fused` or lone pointwise op), directly or across a single-use
/// unpinned `OpKind::Broadcast`, bounded by expansion ratio, recomputed step budget, and
/// boundary-traffic vs extra-read bytes.
fn inline_broadcast_fused_producers(g: &Graph) -> Result<Graph, EditError> {
    let mut current = g.clone();
    loop {
        let n_vals = current.values().len();
        let n_eqns = current.eqns().len();
        let mut producer: ValueTable<Option<usize>> = ValueTable::filled(n_vals, None);
        let mut readers: ValueTable<Vec<usize>> = ValueTable::filled(n_vals, Vec::new());
        for (e, eqn) in current.eqns().iter().enumerate() {
            producer[eqn.out] = Some(e);
            for operand in &eqn.inputs {
                if let Atom::Value(v) = operand
                    && readers[*v].last() != Some(&e)
                {
                    readers[*v].push(e);
                }
            }
        }
        let pinned: HashSet<ValueId> = current.pinned_values().collect();
        let mut replacements: HashMap<usize, Eqn> = HashMap::new();
        let mut dropped: HashSet<usize> = HashSet::new();
        let mut touched: HashSet<usize> = HashSet::new();

        for (c_idx, c_eqn) in current.eqns().iter().enumerate() {
            if touched.contains(&c_idx) {
                continue;
            }
            let Some((cons_reg, cons_leaves)) = f32_pointwise_region(&current, c_eqn) else {
                continue;
            };
            let cons_ty = current.aval(c_eqn.out);
            let s_c = &cons_ty.shape;
            let numel_c = shape_numel(s_c);
            if numel_c == 0 {
                continue;
            }

            let mut merged_pick: Option<(Eqn, Vec<usize>)> = None;
            for (slot, leaf) in cons_leaves.iter().enumerate() {
                let Atom::Value(leaf_val) = *leaf else {
                    continue;
                };
                if pinned.contains(&leaf_val) || readers[leaf_val].as_slice() != [c_idx] {
                    continue;
                }
                let Some(direct_p) = producer[leaf_val] else {
                    continue;
                };
                if touched.contains(&direct_p) {
                    continue;
                }
                let (p_idx, v_p, bcast_idx) = match &current.eqns()[direct_p].op {
                    OpKind::Broadcast { .. } => {
                        let [Atom::Value(src)] = current.eqns()[direct_p].inputs.as_slice() else {
                            continue;
                        };
                        if pinned.contains(src) || readers[*src].as_slice() != [direct_p] {
                            continue;
                        }
                        let Some(src_p) = producer[*src] else {
                            continue;
                        };
                        if touched.contains(&src_p) {
                            continue;
                        }
                        (src_p, *src, Some(direct_p))
                    }
                    _ => (direct_p, leaf_val, None),
                };
                let p_eqn = &current.eqns()[p_idx];
                let Some((prod_reg, prod_leaves)) = f32_pointwise_region(&current, p_eqn) else {
                    continue;
                };
                let prod_ty = current.aval(v_p);
                let s_p = &prod_ty.shape;
                if s_p == s_c {
                    continue;
                }
                let numel_p = shape_numel(s_p);
                if numel_p == 0 || !broadcasts_to(s_p, s_c) {
                    continue;
                }
                let ratio = numel_c / numel_p;
                if ratio <= 1
                    || ratio > MAX_BROADCAST_INLINE_RATIO
                    || prod_reg.steps.len().saturating_mul(ratio) > MAX_BROADCAST_INLINE_WORK
                    || cons_reg.steps.len() + prod_reg.steps.len() > MAX_BROADCAST_INLINE_STEPS
                {
                    continue;
                }
                let out_p_bytes = numel_p.saturating_mul(prod_ty.dtype.byte_size());
                let saved_boundary_bytes = out_p_bytes
                    .saturating_mul(1 + ratio)
                    .saturating_add(LAUNCH_BOUNDARY_EQUIV_BYTES);
                let mut new_leaf_bytes = 0usize;
                for p_leaf in &prod_leaves {
                    let Atom::Value(lv) = *p_leaf else {
                        continue;
                    };
                    let already_in_cons = cons_leaves.iter().enumerate().any(|(i, other)| {
                        i != slot && matches!(other, Atom::Value(cv) if *cv == lv)
                    });
                    if !already_in_cons {
                        let lv_ty = current.aval(lv);
                        new_leaf_bytes = new_leaf_bytes.saturating_add(
                            shape_numel(&lv_ty.shape).saturating_mul(lv_ty.dtype.byte_size()),
                        );
                    }
                }
                let extra_read_bytes = new_leaf_bytes.saturating_mul(ratio - 1);
                if extra_read_bytes > saved_boundary_bytes {
                    continue;
                }
                let (merged_reg, merged_leaves) =
                    merge_broadcast_regions(&prod_reg, &prod_leaves, &cons_reg, &cons_leaves, slot);
                let merged_in_tys: Vec<TensorType> = merged_leaves
                    .iter()
                    .map(|a| match a {
                        Atom::Value(v) => current.aval(*v).clone(),
                        Atom::Lit(s) => s.ty(),
                    })
                    .collect();
                if merged_reg.infer(&merged_in_tys).as_ref() != Ok(cons_ty) {
                    continue;
                }
                let mut to_drop = vec![p_idx];
                if let Some(b_idx) = bcast_idx {
                    to_drop.push(b_idx);
                }
                merged_pick = Some((
                    Eqn {
                        op: OpKind::Fused(merged_reg),
                        inputs: merged_leaves,
                        out: c_eqn.out,
                        layer: c_eqn.layer,
                    },
                    to_drop,
                ));
                break;
            }
            if let Some((merged_eqn, to_drop)) = merged_pick {
                touched.insert(c_idx);
                for d in &to_drop {
                    touched.insert(*d);
                    dropped.insert(*d);
                }
                replacements.insert(c_idx, merged_eqn);
            }
        }

        if replacements.is_empty() {
            return Ok(current);
        }
        let mut next_eqns = Vec::with_capacity(n_eqns - dropped.len());
        for (e, eqn) in current.eqns().iter().enumerate() {
            if let Some(rep) = replacements.remove(&e) {
                next_eqns.push(rep);
            } else if !dropped.contains(&e) {
                next_eqns.push(eqn.clone());
            }
        }
        current = with_eqns(&current, next_eqns)?;
    }
}

/// The contraction epilogue fuse rule: a contraction head whose result feeds a closed DAG of float pointwise
/// steps becomes one [`OpKind::ContractionEpilogue`] at the DAG's unique exit equation, so a bias, a residual
/// add or a multi-use activation diamond (`silu`, `gelu`, `relu^2`, clamped or scaled activations) rides in the
/// contraction kernel's store instead of costing a dispatch and a round trip through memory. This is the only
/// producer of the op: tracers state the contraction and the pointwise ops, never the fused form.
///
/// Starting from a contraction head, the rule grows a closed DAG over [`is_epilogue_step`] equations whose
/// internal values are unpinned and have every reader inside the DAG; once a closed single-exit DAG is reached
/// it is recorded and growth tries to extend past that exit, stopping before any external reader, pinned value,
/// or binary step whose other operand is another contraction head reading the same activation (keeping sibling
/// projections like `q/k/v` and `gate/up` independent for barrier elision and horizontal fusion). Steps keep
/// their topological program order inside the [`FusedRegion`], and every external operand (including a folded
/// single-use `Broadcast`) is defined strictly before the DAG exit equation where the fused equation sits.
///
/// Near misses stay as they were: a head with an escaping consumer, a reducing or reshaping consumer, a step
/// that changes the shape or the dtype, and a head `head_lowers` refuses (the planner's schedule for it takes
/// no epilogue).
pub(crate) fn fuse_contraction_epilogues(
    g: &Graph,
    head_lowers: impl Fn(&Graph, &Eqn) -> bool,
) -> Result<Graph, EditError> {
    // Evaluate `head_lowers` lazily against the input graph `g` only for heads with an epilogue to
    // fuse so callers caching views over `g` always observe `g`.
    let orig_g = g;
    let lowered_heads: std::cell::RefCell<HashMap<ValueId, bool>> =
        std::cell::RefCell::new(HashMap::new());
    let check_head = |head: &Eqn| -> bool {
        if let Some(&cached) = lowered_heads.borrow().get(&head.out) {
            return cached;
        }
        let ok = head_lowers(orig_g, head);
        lowered_heads.borrow_mut().insert(head.out, ok);
        ok
    };
    let aligned = pull_pointwise_across_equal_numel_views(g, Some(&check_head))?;
    let g = &aligned;
    let mut producer: ValueTable<Option<usize>> = ValueTable::filled(g.values().len(), None);
    let mut uses: ValueTable<usize> = ValueTable::filled(g.values().len(), 0);
    let mut readers: ValueTable<Vec<usize>> = ValueTable::filled(g.values().len(), Vec::new());
    for (e, eqn) in g.eqns().iter().enumerate() {
        producer[eqn.out] = Some(e);
        for operand in &eqn.inputs {
            if let Atom::Value(v) = operand {
                uses[*v] += 1;
                if readers[*v].last() != Some(&e) {
                    readers[*v].push(e);
                }
            }
        }
    }
    let pinned: HashSet<ValueId> = g.pinned_values().collect();
    let single_use = |v: ValueId| uses[v] == 1 && !pinned.contains(&v);
    let mut fused_at: HashMap<usize, Eqn> = HashMap::new();
    let mut absorbed: HashSet<usize> = HashSet::new();
    for (h, head) in g.eqns().iter().enumerate() {
        if absorbed.contains(&h) {
            continue;
        }
        let Some(contraction) = epilogue_head(g, head) else {
            continue;
        };
        let head_ty = g.aval(head.out);
        let can_absorb = |step_idx: usize| -> bool {
            if absorbed.contains(&step_idx) || fused_at.contains_key(&step_idx) {
                return false;
            }
            let step = &g.eqns()[step_idx];
            if !is_epilogue_step(g, step, head_ty) {
                return false;
            }
            // Do not absorb a binary step whose other operand is a later contraction head reading the same
            // activation: this prevents dragging an earlier sibling head (`gate`, `y0`) past a later sibling
            // (`up`, `y1`) so the earlier head keeps its own epilogue without depending on the later one,
            // while still letting the later head absorb the binary step without adding a dispatch.
            if matches!(step.op, OpKind::Binary(_))
                && let Some(Atom::Value(head_act)) = head.inputs.first()
            {
                let reads_later_sibling_head = step.inputs.iter().any(|operand| {
                    let Atom::Value(v) = operand else {
                        return false;
                    };
                    if *v == head.out {
                        return false;
                    }
                    let Some(p) = producer[*v] else {
                        return false;
                    };
                    if p <= h {
                        return false;
                    }
                    let other = &g.eqns()[p];
                    epilogue_head(g, other).is_some()
                        && matches!(other.inputs.first(), Some(Atom::Value(a)) if a == head_act)
                });
                if reads_later_sibling_head {
                    return false;
                }
            }
            true
        };

        let mut best: Option<Vec<usize>> = None;
        let mut current: HashSet<usize> = HashSet::new();
        let mut exit_val = head.out;
        'grow: loop {
            if pinned.contains(&exit_val) || readers[exit_val].is_empty() {
                break;
            }
            let mut candidate = current.clone();
            for &r in &readers[exit_val] {
                if !can_absorb(r) {
                    break 'grow;
                }
                candidate.insert(r);
            }
            let mut max_idx = candidate
                .iter()
                .copied()
                .max()
                .expect("readers[exit_val] is non-empty");
            let mut closed: HashSet<usize> = current.clone();
            loop {
                let mut to_close: Vec<usize> = candidate
                    .iter()
                    .copied()
                    .filter(|&e| e < max_idx && !closed.contains(&e))
                    .collect();
                if to_close.is_empty() {
                    break;
                }
                to_close.sort_unstable();
                for e in to_close {
                    let out = g.eqns()[e].out;
                    if pinned.contains(&out) || readers[out].is_empty() {
                        break 'grow;
                    }
                    for &r in &readers[out] {
                        if !candidate.contains(&r) {
                            if !can_absorb(r) {
                                break 'grow;
                            }
                            candidate.insert(r);
                            if r > max_idx {
                                max_idx = r;
                            }
                        }
                    }
                    closed.insert(e);
                }
            }
            current = candidate;
            let mut ordered: Vec<usize> = current.iter().copied().collect();
            ordered.sort_unstable();
            best = Some(ordered);
            exit_val = g.eqns()[max_idx].out;
        }
        let Some(chain) = best else {
            continue;
        };
        let Some(&root) = chain.last() else {
            continue;
        };
        // Asked only of a head with an epilogue to fuse: the answer plans the head.
        if !check_head(head) {
            continue;
        }
        // The region's inputs: the head result (local 0), then every other value the DAG reads, in step
        // order. A single-use `Broadcast` of a value is read through: the leaf is its source, which the
        // epilogue reads at the output element's broadcast position, so the expanded copy (or a view of it)
        // is never made.
        let chain_values: HashSet<ValueId> = chain.iter().map(|&c| g.eqns()[c].out).collect();
        let mut extras: Vec<ValueId> = Vec::new();
        let mut leaf_of: HashMap<ValueId, usize> = HashMap::new();
        let mut folded: Vec<usize> = Vec::new();
        let mut available = true;
        for &c in &chain {
            for operand in &g.eqns()[c].inputs {
                let Atom::Value(v) = operand else {
                    continue;
                };
                if *v == head.out || chain_values.contains(v) || leaf_of.contains_key(v) {
                    continue;
                }
                let source = match producer[*v].map(|b| (b, &g.eqns()[b])) {
                    Some((b, broadcast))
                        if matches!(broadcast.op, OpKind::Broadcast { .. })
                            && single_use(*v)
                            && !absorbed.contains(&b)
                            && !fused_at.contains_key(&b)
                            && matches!(
                                broadcast.inputs.as_slice(),
                                [Atom::Value(s)] if g.aval(*s).dtype == g.aval(*v).dtype
                            ) =>
                    {
                        let [Atom::Value(s)] = broadcast.inputs.as_slice() else {
                            unreachable!("matched a one-operand broadcast above");
                        };
                        folded.push(b);
                        *s
                    }
                    _ => *v,
                };
                if producer[source].is_some_and(|p| p >= root) {
                    available = false;
                    break;
                }
                let position = extras.iter().position(|e| *e == source).unwrap_or_else(|| {
                    extras.push(source);
                    extras.len() - 1
                });
                leaf_of.insert(*v, position);
            }
            if !available {
                break;
            }
        }
        if !available {
            continue;
        }
        let n_inputs = 1 + extras.len();
        let local_of = |v: ValueId| -> LocalId {
            LocalId::new(if v == head.out {
                0
            } else if let Some(position) = chain.iter().position(|&c| g.eqns()[c].out == v) {
                n_inputs + position
            } else {
                1 + leaf_of[&v]
            })
        };
        let steps: Vec<FusedStep> = chain
            .iter()
            .map(|&c| FusedStep {
                op: to_fused_op(&g.eqns()[c].op),
                inputs: g.eqns()[c]
                    .inputs
                    .iter()
                    .map(|operand| match operand {
                        Atom::Value(v) => FusedOperand::Local(local_of(*v)),
                        Atom::Lit(scalar) => FusedOperand::Lit(*scalar),
                    })
                    .collect(),
            })
            .collect();
        let op = OpKind::ContractionEpilogue {
            head: contraction,
            prologue: None,
            region: FusedRegion {
                n_inputs,
                steps,
                output: LocalId::new(n_inputs + chain.len() - 1),
                pack: Vec::new(),
            },
        };
        let mut inputs = head.inputs.clone();
        inputs.extend(extras.into_iter().map(Atom::Value));
        let operand_types: Vec<_> = inputs
            .iter()
            .map(|operand| match operand {
                Atom::Value(v) => g.aval(*v).clone(),
                Atom::Lit(scalar) => scalar.ty(),
            })
            .collect();
        // The fused equation must type exactly as the DAG's exit equation did.
        if op.infer(&operand_types).as_ref() != Ok(g.aval(g.eqns()[root].out)) {
            continue;
        }
        fused_at.insert(
            root,
            Eqn {
                op,
                inputs,
                out: g.eqns()[root].out,
                layer: g.eqns()[root].layer,
            },
        );
        absorbed.insert(h);
        absorbed.extend(chain.iter().copied().filter(|&c| c != root));
        absorbed.extend(folded);
    }
    let eqns = g
        .eqns()
        .iter()
        .enumerate()
        .filter(|(e, _)| !absorbed.contains(e))
        .map(|(e, eqn)| fused_at.remove(&e).unwrap_or_else(|| eqn.clone()))
        .collect();
    with_eqns(g, eqns)
}

/// The [`ContractionHead`] of `eqn` when it is a contraction an epilogue can follow: a `MatMul` whose operands
/// and result share one float dtype (a mixed-dtype matmul is the tensor-core and decode-GEMV arms' contract), an
/// `IndexedMatMul` of one float dtype (the routed expert matmul, whose gate weighting is the epilogue), a
/// `DenseContraction`, or a block-diagonal (`Blocks(b >= 1)`) or indexed `PackedContraction`.
fn epilogue_head(g: &Graph, eqn: &Eqn) -> Option<ContractionHead> {
    match &eqn.op {
        OpKind::DenseContraction { weight, precision } => Some(ContractionHead::Dense {
            weight: *weight,
            precision: *precision,
        }),
        // Any block-diagonal (`Blocks(b >= 1)`) or indexed packed contraction: both packed schedules (Gemv and
        // RegisterTiled) carry an epilogue (`epilogue_head_lowers` asks the planned request).
        OpKind::PackedContraction {
            descriptor,
            rows: rows @ (ContractionRows::Blocks(1..) | ContractionRows::Indexed { .. }),
            precision,
        } => Some(ContractionHead::Packed {
            descriptor: *descriptor,
            rows: *rows,
            precision: *precision,
        }),
        OpKind::IndexedMatMul { rows, precision } => {
            let [Atom::Value(x), Atom::Value(w), Atom::Value(_)] = eqn.inputs.as_slice() else {
                return None;
            };
            let dtype = g.aval(eqn.out).dtype;
            // An f32 contraction over an f32 or BF16 expert stack (the packed lane widens in-register).
            let weight_fits = g.aval(*w).dtype == dtype
                || (dtype == DType::F32 && g.aval(*w).dtype == DType::BF16);
            (is_float(dtype) && g.aval(*x).dtype == dtype && weight_fits).then_some(
                ContractionHead::Indexed {
                    rows: *rows,
                    precision: *precision,
                },
            )
        }
        OpKind::MatMul { precision, .. } => {
            let [Atom::Value(a), Atom::Value(b)] = eqn.inputs.as_slice() else {
                return None;
            };
            let dtype = g.aval(eqn.out).dtype;
            (is_float(dtype) && g.aval(*a).dtype == dtype && g.aval(*b).dtype == dtype).then_some(
                ContractionHead::MatMul {
                    precision: *precision,
                },
            )
        }
        _ => None,
    }
}

/// Whether `step` can follow a contraction head of type `head_ty` inside an epilogue: a float pointwise
/// equation with the head's shape and dtype, so every step's operands broadcast into the head's output.
fn is_epilogue_step(g: &Graph, step: &Eqn, head_ty: &TensorType) -> bool {
    let out = g.aval(step.out);
    is_fusable(g, step)
        && out == head_ty
        && step.inputs.iter().all(|operand| match operand {
            Atom::Value(v) => g.aval(*v).dtype == out.dtype,
            Atom::Lit(_) => true,
        })
}

fn is_float(dtype: DType) -> bool {
    matches!(dtype, DType::F32 | DType::BF16 | DType::F16)
}

fn fuse_i32_pack_concat(
    g: &Graph,
    producer: &ValueTable<Option<usize>>,
    pinned: &HashSet<ValueId>,
    fused_at: &mut HashMap<usize, Eqn>,
    absorbed: &mut HashSet<usize>,
) {
    let n_eqns = g.eqns().len();
    let mut consumers: ValueTable<Vec<usize>> = ValueTable::filled(g.values().len(), Vec::new());
    for (index, eqn) in g.eqns().iter().enumerate() {
        for input in &eqn.inputs {
            if let Atom::Value(value) = input {
                consumers[*value].push(index);
            }
        }
    }
    let same_shape = |left: ValueId, right: ValueId| g.aval(left).shape == g.aval(right).shape;
    let mut claimed: HashSet<usize> = fused_at
        .keys()
        .copied()
        .chain(absorbed.iter().copied())
        .collect();

    for concat_idx in 0..n_eqns {
        if claimed.contains(&concat_idx) {
            continue;
        }
        let OpKind::Concat { axis } = g.eqns()[concat_idx].op else {
            continue;
        };
        if g.aval(g.eqns()[concat_idx].out).dtype != DType::I32 {
            continue;
        }
        let mut parts: Vec<ValueId> = Vec::new();
        let mut part_eqns: Vec<usize> = Vec::new();
        let mut valid = true;
        for input in &g.eqns()[concat_idx].inputs {
            let Atom::Value(value) = input else {
                valid = false;
                break;
            };
            let Some(producer_eqn) = producer[*value] else {
                valid = false;
                break;
            };
            if claimed.contains(&producer_eqn)
                || pinned.contains(value)
                || !is_i32_pointwise(g, &g.eqns()[producer_eqn])
            {
                valid = false;
                break;
            }
            let shape = &g.aval(*value).shape;
            if shape.last() != Some(&1) || axis + 1 != shape.len() {
                valid = false;
                break;
            }
            if !parts.is_empty() && !same_shape(parts[0], *value) {
                valid = false;
                break;
            }
            parts.push(*value);
            part_eqns.push(producer_eqn);
        }
        if !valid || parts.len() < 2 {
            continue;
        }
        let part_shape_id = parts[0];
        let mut ancestors = vec![false; n_eqns];
        let mut pending = part_eqns.clone();
        for &part_eqn in &part_eqns {
            ancestors[part_eqn] = true;
        }
        while let Some(current) = pending.pop() {
            for input in &g.eqns()[current].inputs {
                let Atom::Value(value) = input else {
                    continue;
                };
                let Some(producer_eqn) = producer[*value] else {
                    continue;
                };
                if claimed.contains(&producer_eqn)
                    || ancestors[producer_eqn]
                    || pinned.contains(value)
                    || !is_i32_pointwise(g, &g.eqns()[producer_eqn])
                    || !same_shape(*value, part_shape_id)
                {
                    continue;
                }
                ancestors[producer_eqn] = true;
                pending.push(producer_eqn);
            }
        }
        let mut in_region = ancestors;
        let mut changed = true;
        while changed {
            changed = false;
            for index in 0..n_eqns {
                if !in_region[index] {
                    continue;
                }
                let out = g.eqns()[index].out;
                let escapes = consumers[out]
                    .iter()
                    .any(|&consumer| consumer != concat_idx && !in_region[consumer]);
                if escapes {
                    in_region[index] = false;
                    changed = true;
                }
            }
        }
        if part_eqns.iter().any(|&index| !in_region[index]) {
            continue;
        }
        let mut members: Vec<usize> = (0..n_eqns).filter(|&index| in_region[index]).collect();
        if members.len() < 2 {
            continue;
        }
        members.sort_unstable();
        let (leaves, operand_of, absorbed_slices) =
            i32_region_leaves(g, &members, producer, &consumers, pinned);
        let n_inputs = leaves.len();
        let steps: Vec<FusedStep> = members
            .iter()
            .map(|&member| FusedStep {
                op: to_fused_op(&g.eqns()[member].op),
                inputs: g.eqns()[member]
                    .inputs
                    .iter()
                    .map(|operand| to_i32_region_operand(operand, &operand_of))
                    .collect(),
            })
            .collect();
        let pack: Vec<LocalId> = parts
            .iter()
            .map(|value| match operand_of[value] {
                FusedOperand::Local(id) => id,
                other => panic!("packed concat part must be a region local, got {other:?}"),
            })
            .collect();
        fused_at.insert(
            concat_idx,
            Eqn {
                op: OpKind::Fused(FusedRegion {
                    n_inputs,
                    steps,
                    output: pack[0],
                    pack,
                }),
                inputs: leaves.into_iter().map(Atom::Value).collect(),
                out: g.eqns()[concat_idx].out,
                layer: g.eqns()[concat_idx].layer,
            },
        );
        claimed.insert(concat_idx);
        for &member in &members {
            claimed.insert(member);
            absorbed.insert(member);
        }
        for slice_eqn in absorbed_slices {
            claimed.insert(slice_eqn);
            absorbed.insert(slice_eqn);
        }
    }
}

fn fuse_closed_i32_pointwise(
    g: &Graph,
    producer: &ValueTable<Option<usize>>,
    pinned: &HashSet<ValueId>,
    fused_at: &mut HashMap<usize, Eqn>,
    absorbed: &mut HashSet<usize>,
) {
    let n_eqns = g.eqns().len();
    let mut consumers: ValueTable<Vec<usize>> = ValueTable::filled(g.values().len(), Vec::new());
    for (index, eqn) in g.eqns().iter().enumerate() {
        for input in &eqn.inputs {
            if let Atom::Value(value) = input {
                consumers[*value].push(index);
            }
        }
    }
    let same_shape = |left: ValueId, right: ValueId| g.aval(left).shape == g.aval(right).shape;
    let mut claimed: HashSet<usize> = fused_at
        .keys()
        .copied()
        .chain(absorbed.iter().copied())
        .collect();

    for root in (0..n_eqns).rev() {
        if claimed.contains(&root) || !is_i32_pointwise(g, &g.eqns()[root]) {
            continue;
        }
        let root_out = g.eqns()[root].out;
        if !pinned.contains(&root_out) && consumers[root_out].is_empty() {
            continue;
        }
        let mut ancestors = vec![false; n_eqns];
        let mut pending = vec![root];
        ancestors[root] = true;
        while let Some(current) = pending.pop() {
            for input in &g.eqns()[current].inputs {
                let Atom::Value(value) = input else {
                    continue;
                };
                let Some(producer_eqn) = producer[*value] else {
                    continue;
                };
                if claimed.contains(&producer_eqn)
                    || ancestors[producer_eqn]
                    || !is_i32_pointwise(g, &g.eqns()[producer_eqn])
                    || !same_shape(*value, root_out)
                {
                    continue;
                }
                ancestors[producer_eqn] = true;
                pending.push(producer_eqn);
            }
        }
        let mut in_region = ancestors.clone();
        for index in 0..n_eqns {
            if index != root && (pinned.contains(&g.eqns()[index].out) || !ancestors[index]) {
                in_region[index] = false;
            }
        }
        let mut changed = true;
        while changed {
            changed = false;
            for index in 0..n_eqns {
                if index == root || !in_region[index] {
                    continue;
                }
                let out = g.eqns()[index].out;
                if consumers[out].iter().any(|&consumer| !in_region[consumer]) {
                    in_region[index] = false;
                    changed = true;
                }
            }
        }
        let mut members: Vec<usize> = (0..n_eqns).filter(|&index| in_region[index]).collect();
        if members.len() < 2 {
            continue;
        }
        members.sort_unstable();
        let region_root = members
            .iter()
            .copied()
            .find(|&index| {
                !members.iter().any(|&member| {
                    g.eqns()[member].inputs.iter().any(|operand| {
                        matches!(operand, Atom::Value(value) if *value == g.eqns()[index].out)
                    })
                })
            })
            .expect("a fused region has exactly one escaping (root) output");
        let (leaves, operand_of, absorbed_slices) =
            i32_region_leaves(g, &members, producer, &consumers, pinned);
        let steps: Vec<FusedStep> = members
            .iter()
            .map(|&member| FusedStep {
                op: to_fused_op(&g.eqns()[member].op),
                inputs: g.eqns()[member]
                    .inputs
                    .iter()
                    .map(|operand| to_i32_region_operand(operand, &operand_of))
                    .collect(),
            })
            .collect();
        let FusedOperand::Local(output) = operand_of[&g.eqns()[region_root].out] else {
            panic!("fused I32 root must be a region local");
        };
        fused_at.insert(
            region_root,
            Eqn {
                op: OpKind::Fused(FusedRegion {
                    n_inputs: leaves.len(),
                    steps,
                    output,
                    pack: Vec::new(),
                }),
                inputs: leaves.into_iter().map(Atom::Value).collect(),
                out: g.eqns()[region_root].out,
                layer: g.eqns()[region_root].layer,
            },
        );
        for &member in &members {
            claimed.insert(member);
            if member != region_root {
                absorbed.insert(member);
            }
        }
        for slice_eqn in absorbed_slices {
            claimed.insert(slice_eqn);
            absorbed.insert(slice_eqn);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use poot_graph_ir::Builder;
    use poot_graph_ir::TensorType;

    fn single_fused_region(g: &Graph) -> &FusedRegion {
        assert_eq!(
            g.eqns().len(),
            1,
            "expected exactly one surviving eqn: {g:?}"
        );
        match &g.eqns()[0].op {
            OpKind::Fused(region) => region,
            other => panic!("expected one Fused region, got {other:?}"),
        }
    }

    /// SC-002 (R481-007): a `Tanh`/`Erf`/`Recip` pointwise chain fuses into one region, matching
    /// what `kernel_mapping::map_fused_op` (`poot-graph-plan`) lowers - `is_fusable` is the gate. Mutation: drop one of the three from
    /// `FUSABLE_FLOAT_UNARY_OPS`; this assertion's step count drops and the row goes red.
    #[test]
    fn recip_tanh_erf_fuse_into_one_region() {
        let b = Builder::for_tests();
        let x = b.constant("x", TensorType::f32(vec![4, 8])).unwrap();
        let g = b.unary(ElementwiseUnOp::Tanh, x).unwrap();
        let e = b.unary(ElementwiseUnOp::Erf, g).unwrap();
        let r = b.unary(ElementwiseUnOp::Recip, e).unwrap();
        let graph = b.finish(r).unwrap();

        let fused = fuse(&graph, crate::passes::RowOutputs::Multiple).unwrap();
        let region = single_fused_region(&fused);
        assert_eq!(
            region.steps.len(),
            3,
            "expected all three ops in one region: {region:?}"
        );
        assert!(
            region
                .steps
                .iter()
                .any(|s| matches!(s.op, FusedOp::Unary(ElementwiseUnOp::Tanh))),
            "missing Tanh step: {region:?}"
        );
        assert!(
            region
                .steps
                .iter()
                .any(|s| matches!(s.op, FusedOp::Unary(ElementwiseUnOp::Erf))),
            "missing Erf step: {region:?}"
        );
        assert!(
            region
                .steps
                .iter()
                .any(|s| matches!(s.op, FusedOp::Unary(ElementwiseUnOp::Recip))),
            "missing Recip step: {region:?}"
        );
    }
    /// Card 630: `silu` reads its input twice (`x / (1 + exp(-x))`), so the producer of `x` fuses only
    /// through the diamond rule: every read of its value is inside one region. `add -> silu` is then one
    /// dispatch, as it was when `Silu` was a primitive. Mutation: delete the diamond loop in `fuse`; the
    /// `add` stays outside and this row sees two equations.
    #[test]
    fn a_producer_read_twice_inside_one_region_fuses() {
        let b = Builder::for_tests();
        let x = b.constant("x", TensorType::f32(vec![4, 8])).unwrap();
        let y = b.constant("y", TensorType::f32(vec![4, 8])).unwrap();
        let sum = b
            .binary(poot_graph_ir::ElementwiseBinOp::Add, x, y)
            .unwrap();
        let out = poot_graph_ir::ops::silu(&b, sum).unwrap();
        let graph = b.finish(out).unwrap();

        let fused = fuse(&graph, crate::passes::RowOutputs::Multiple).unwrap();
        let region = single_fused_region(&fused);
        assert_eq!(
            region.steps.len(),
            5,
            "add + the four silu steps: {region:?}"
        );
    }

    /// The diamond rule's other half: a value also read outside the region (here by a `Reshape`) still
    /// escapes, so its producer stays a plain equation. Mutation: drop the `all(..)` reader check; the
    /// `add` is absorbed although the `Reshape` still reads it, and the plain `Add` count goes to zero.
    #[test]
    fn a_producer_read_outside_the_region_does_not_fuse() {
        let b = Builder::for_tests();
        let x = b.constant("x", TensorType::f32(vec![4, 8])).unwrap();
        let y = b.constant("y", TensorType::f32(vec![4, 8])).unwrap();
        let sum = b
            .binary(poot_graph_ir::ElementwiseBinOp::Add, x, y)
            .unwrap();
        let act = b
            .reshape(poot_graph_ir::ops::silu(&b, sum).unwrap(), vec![32])
            .unwrap();
        let out = b
            .binary(
                poot_graph_ir::ElementwiseBinOp::Mul,
                act,
                b.reshape(sum, vec![32]).unwrap(),
            )
            .unwrap();
        let graph = b.finish(out).unwrap();

        let fused = fuse(&graph, crate::passes::RowOutputs::Multiple).unwrap();
        let plain_adds = fused
            .eqns()
            .iter()
            .filter(|e| matches!(e.op, OpKind::Binary(poot_graph_ir::ElementwiseBinOp::Add)))
            .count();
        assert_eq!(plain_adds, 1, "the escaping add stays outside: {fused:?}");
    }

    /// Under `RowOutputs::Single` (AIE), `keepdim=false` reduce trailing external-leaf pointwise
    /// absorption must not run because AIE row kernels do not write per-row scalar outputs.
    /// Under `RowOutputs::Multiple` (GPU), the same graph fuses into one `OpKind::FusedRow`.
    #[test]
    fn keepdim_false_reduce_trailing_add_respects_row_outputs_single() {
        let b = Builder::for_tests();
        let x = b.constant("x", TensorType::f32(vec![1, 16, 4])).unwrap();
        let residual = b
            .constant("residual", TensorType::f32(vec![1, 1, 16]))
            .unwrap();
        let red = b.reduce(RedOp::Sum, x, 2, false).unwrap();
        let view = b.reshape(red, vec![1, 1, 16]).unwrap();
        let out = b.binary(ElementwiseBinOp::Add, view, residual).unwrap();
        let graph = b.finish(out).unwrap();

        let gpu_fused = fuse(&graph, RowOutputs::Multiple).unwrap();
        assert_eq!(
            gpu_fused
                .eqns()
                .iter()
                .filter(|e| matches!(e.op, OpKind::FusedRow(_)))
                .count(),
            1,
            "GPU fuses reduce + trailing residual add into one FusedRow: {gpu_fused:?}"
        );

        let aie_fused = fuse(&graph, RowOutputs::Single).unwrap();
        assert_eq!(
            aie_fused
                .eqns()
                .iter()
                .filter(|e| matches!(e.op, OpKind::FusedRow(_)))
                .count(),
            0,
            "AIE RowOutputs::Single must not form a scalar-output FusedRow: {aie_fused:?}"
        );
        assert!(
            aie_fused
                .eqns()
                .iter()
                .any(|e| matches!(e.op, OpKind::Reduce { keepdim: false, .. })),
            "AIE keeps the standalone keepdim=false Reduce: {aie_fused:?}"
        );
    }

    /// POOT-1784: a 3-layer residual `Add -> rmsnorm` chain fuses every residual `Add` into the
    /// next layer's `FusedRow` with `SideOutput` under `RowOutputs::Multiple`, while leaving
    /// `RowOutputs::Single` (AIE) strictly single-output (`0` `SideOutput`s).
    #[test]
    fn multi_layer_residual_side_output_respects_row_outputs_single() {
        let b = Builder::for_tests();
        let x0 = b.constant("x", TensorType::f32(vec![1, 4, 8])).unwrap();
        let mut x = x0;
        for layer in 0..3 {
            let nw = b
                .constant(&format!("nw_{layer}"), TensorType::f32(vec![8]))
                .unwrap();
            let normed = poot_graph_ir::ops::rmsnorm(&b, x, nw, 1e-6).unwrap();
            let w = b
                .constant(&format!("w_{layer}"), TensorType::f32(vec![8, 8]))
                .unwrap();
            let proj = poot_graph_ir::ops::linear(&b, normed, w, None).unwrap();
            x = b.binary(ElementwiseBinOp::Add, x, proj).unwrap();
        }
        let nw_final = b.constant("nw_final", TensorType::f32(vec![8])).unwrap();
        let out = poot_graph_ir::ops::rmsnorm(&b, x, nw_final, 1e-6).unwrap();
        let g = b.finish(out).unwrap();

        let multi = fuse(&g, RowOutputs::Multiple).unwrap();
        assert_eq!(
            multi
                .eqns()
                .iter()
                .filter(|e| matches!(e.op, OpKind::SideOutput { .. }))
                .count(),
            2,
            "RowOutputs::Multiple emits 2 SideOutputs across 3 layers: {multi:?}"
        );
        assert!(
            multi
                .eqns()
                .iter()
                .all(|e| !matches!(e.op, OpKind::Binary(_) | OpKind::Fused(_))),
            "RowOutputs::Multiple absorbs every residual Add: {multi:?}"
        );

        let single = fuse(&g, RowOutputs::Single).unwrap();
        assert_eq!(
            single
                .eqns()
                .iter()
                .filter(|e| matches!(e.op, OpKind::SideOutput { .. }))
                .count(),
            0,
            "RowOutputs::Single must not emit SideOutputs: {single:?}"
        );
    }
}
