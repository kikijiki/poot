//! Post-projection row / rotary / in-place KV state-write fusion (`fuse_row_rotary_sinks`).
//!
//! Runs on GPU targets after `fuse`, `fuse_widening_casts`, `fuse_index_casts`, and
//! `slice_of_concat`, and before `store_narrowed_activations`.
//!
//! 1. **Vertical folding**: Collapses decode-scale chains of
//!    `[FusedRow ->] [Reshape/noop-Transpose ->] [Rope ->] [Reshape/noop-Transpose ->] [Cast ->] [DynamicUpdateSlice | ScatterUpdate]`
//!    sharing a common row width `D <= MAX_ROW_SINK_COLS` into a single [`OpKind::FusedRow`]
//!    region using [`RowStep::Reshape`], [`RowStep::Rope`], [`RowStep::WriteSlice`], and
//!    [`RowStep::ScatterRows`]. State-write sinks are folded only at unit update extent (`T == 1`)
//!    and only when the base state input satisfies all in-place donation preconditions.
//! 2. **Horizontal multi-arm grouping**: Groups `2..=MAX_ARMS_PER_GROUP` independent same-width
//!    `D` arms within the same layer (or sharing a common rotary/position operand when unlayered)
//!    whose combined row count fits `total_rows <= MAX_ROW_SINK_ROWS` and whose contracted DAG
//!    remains acyclic, emitting one [`OpKind::FusedRow`] plus `OpKind::SideOutput` projections.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};

use poot_graph_ir::{
    Atom, EditError, Eqn, FusedOperand, Graph, LayerIndex, LocalId, OpKind, RowRegion, RowStep,
    Storage, ValueId, ValueTable,
};
use poot_target::DeviceCaps;
use poot_tensor::DType;

use super::dtype::transpose_is_noop;
use super::with_eqns;

/// Maximum last-axis row width `D` eligible for rotary/sink row fusion (matches LDS staging cap).
const MAX_ROW_SINK_COLS: usize = 1024;

/// Maximum combined rows per merged decode row launch (`total_rows <= 256`). Prefill-scale row
/// launches already saturate the device and stay separate.
const MAX_ROW_SINK_ROWS: usize = 256;

/// Maximum independent arms horizontally grouped into one multi-arm `FusedRow` kernel.
const MAX_ARMS_PER_GROUP: usize = 4;

/// Parsed in-place state-write sink at the tail of one vertical chain.
#[derive(Clone, Debug)]
enum ParsedSink {
    WriteSlice {
        base: ValueId,
        index: Atom,
        axis: usize,
    },
    ScatterRows {
        base: ValueId,
        slots: ValueId,
    },
}

impl ParsedSink {
    fn base(&self) -> ValueId {
        match self {
            Self::WriteSlice { base, .. } | Self::ScatterRows { base, .. } => *base,
        }
    }
}

/// Parsed half-split rotary step inside one vertical chain.
#[derive(Clone, Debug)]
struct ParsedRope {
    cos: ValueId,
    sin: ValueId,
    rot: usize,
}

/// One candidate vertical chain `[FusedRow ->] [Reshape ->] [Rope ->] [Reshape ->] [Sink]`.
#[derive(Clone, Debug)]
struct RowArmChain {
    /// Root equation index (produces `out`).
    root_idx: usize,
    /// Output `ValueId` reused by the fused `FusedRow` (or its `SideOutput`).
    out: ValueId,
    /// Layer scope of the root equation.
    layer: Option<LayerIndex>,
    /// All equation indices absorbed into this chain (including `root_idx`).
    absorbed: Vec<usize>,
    /// Number of compute dispatches merged (`FusedRow`, `Rope`, `Cast`, `Sink`).
    compute_stages: usize,
    /// Common row width `D` (last axis of pre-sink row tensors).
    row_width: usize,
    /// Row count owned by this arm (`product(leading_dims)`).
    num_rows: usize,
    /// Reduction axis if this arm absorbs a `FusedRow` with a `Reduce` step.
    reduce_axis: Option<usize>,
    /// Optional producer `FusedRow` absorbed as this arm's head: `(region, eqn_inputs)`.
    head_row: Option<(RowRegion, Vec<ValueId>)>,
    /// Pre-post row input `ValueId` when `head_row` is `None`.
    direct_input: Option<ValueId>,
    /// Optional shape-preserving reshape between `head_row`/input and `Rope`.
    pre_rope_reshape: Option<Vec<usize>>,
    /// Optional `Rope` step.
    rope: Option<ParsedRope>,
    /// Optional shape-preserving reshape between `Rope` and `sink` (or before `sink` when no `Rope`).
    post_rope_reshape: Option<Vec<usize>>,
    /// Optional in-place state-write sink.
    sink: Option<ParsedSink>,
    /// External `ValueId`s read by this chain (excluding absorbed intermediates and donated `base`).
    ext_reads: Vec<ValueId>,
    /// Shared grouping anchors (`cos`, `sin`, runtime `index`, `slots`) for unlayered graphs.
    grouping_anchors: Vec<ValueId>,
}

/// Follow `Reshape` and same-dtype `Cast` aliases to compute each value's storage root, matching
/// `state_commit.rs` so donation preconditions agree with `state_commit_from_aliases`.
fn compute_alias_roots(g: &Graph) -> ValueTable<ValueId> {
    let mut roots: ValueTable<ValueId> = g.values().ids().collect();
    for eqn in g.eqns() {
        let aliased = match (&eqn.op, eqn.inputs.as_slice()) {
            (OpKind::Reshape { .. }, [Atom::Value(src)]) => Some(*src),
            (OpKind::Cast { to }, [Atom::Value(src)]) if g.aval(*src).dtype == *to => Some(*src),
            _ => None,
        };
        if let Some(src) = aliased {
            roots[eqn.out] = roots[src];
        }
    }
    roots
}

/// Precomputed graph-wide state-donation facts (matching `state_commit.rs` preconditions).
struct DonationContext {
    roots: ValueTable<ValueId>,
    last_read_of_root: HashMap<ValueId, usize>,
    observed_roots: HashSet<ValueId>,
    /// Maps a unique, donatable `state_output` root to its paired `state_input`.
    donatable_state_for_output: HashMap<ValueId, ValueId>,
    /// Equations reading each `state_input` root (used for anti-dependency edges).
    readers_of_root: HashMap<ValueId, Vec<usize>>,
}

impl DonationContext {
    fn of(g: &Graph) -> Self {
        let roots = compute_alias_roots(g);
        let state_edges: Vec<(ValueId, ValueId, ValueId)> = g
            .state()
            .map(|(state_in, state_out)| (state_in, state_out, roots[state_out]))
            .collect();
        let mut root_counts: HashMap<ValueId, usize> = HashMap::new();
        for &(_, _, state_root) in &state_edges {
            *root_counts.entry(state_root).or_default() += 1;
        }
        let mut last_read_of_root: HashMap<ValueId, usize> = HashMap::new();
        let mut readers_of_root: HashMap<ValueId, Vec<usize>> = HashMap::new();
        for (eqn_idx, eqn) in g.eqns().iter().enumerate() {
            for operand in &eqn.inputs {
                if let Atom::Value(val) = operand {
                    let root = roots[*val];
                    last_read_of_root
                        .entry(root)
                        .and_modify(|last| *last = (*last).max(eqn_idx))
                        .or_insert(eqn_idx);
                    readers_of_root.entry(root).or_default().push(eqn_idx);
                }
            }
        }
        let observed_roots: HashSet<ValueId> =
            g.observable_values().map(|val| roots[val]).collect();
        let mut donatable_state_for_output: HashMap<ValueId, ValueId> = HashMap::new();
        for (edge_idx, &(state_in, _, state_root)) in state_edges.iter().enumerate() {
            if state_root == state_in {
                continue;
            }
            let unique_source = root_counts.get(&state_root) == Some(&1);
            let not_another_source =
                state_edges
                    .iter()
                    .enumerate()
                    .all(|(other_idx, &(_, _, other_root))| {
                        other_idx == edge_idx || other_root != state_in
                    });
            let not_observed = !observed_roots.contains(&state_in);
            if unique_source && not_another_source && not_observed {
                donatable_state_for_output.insert(state_root, state_in);
            }
        }
        Self {
            roots,
            last_read_of_root,
            observed_roots,
            donatable_state_for_output,
            readers_of_root,
        }
    }

    fn can_donate_sink(&self, g: &Graph, eqn_idx: usize, base: ValueId) -> bool {
        let eqn = &g.eqns()[eqn_idx];
        let base_root = self.roots[base];
        if g.meta(base_root).storage != Storage::State {
            return false;
        }
        if self.donatable_state_for_output.get(&eqn.out) != Some(&base_root) {
            return false;
        }
        if self.observed_roots.contains(&base_root) {
            return false;
        }
        // Every non-base operand of the sink must not alias `base_root`.
        let independent = eqn
            .inputs
            .iter()
            .skip(1)
            .all(|operand| !matches!(operand, Atom::Value(v) if self.roots[*v] == base_root));
        if !independent {
            return false;
        }
        // `base_root` must not be read by any equation after `eqn_idx`.
        self.last_read_of_root
            .get(&base_root)
            .is_none_or(|&last| last <= eqn_idx)
    }
}

/// Whether `dtype` is a supported state-sink store dtype on `caps`.
fn sink_dtype_supported(dtype: DType, caps: &DeviceCaps) -> bool {
    match dtype {
        DType::F32 | DType::F16 => true,
        DType::BF16 => caps.native_two_byte_floats,
        _ => false,
    }
}

/// Walk backward across single-use, unpinned equal-numel `Reshape` and no-op `Transpose` equations
/// preserving row width `d` and dtype `F32`. Returns `(origin_value, absorbed_eqns, needs_reshape)`.
fn walk_row_views(
    g: &Graph,
    start: ValueId,
    d: usize,
    producer: &ValueTable<Option<usize>>,
    uses: &ValueTable<usize>,
    pinned: &HashSet<ValueId>,
    claimed: &HashSet<usize>,
) -> (ValueId, Vec<usize>, Option<Vec<usize>>) {
    let target_shape = g.aval(start).shape.clone();
    let mut cur = start;
    let mut absorbed = Vec::new();
    while let Some(pe) = producer[cur] {
        if claimed.contains(&pe) || uses[cur] != 1 || pinned.contains(&cur) {
            break;
        }
        let eqn = &g.eqns()[pe];
        let src = match (&eqn.op, eqn.inputs.as_slice()) {
            (OpKind::Reshape { .. }, [Atom::Value(src)]) => Some(*src),
            (OpKind::Transpose { perm }, [Atom::Value(src)])
                if transpose_is_noop(&g.aval(*src).shape, perm) =>
            {
                Some(*src)
            }
            _ => None,
        };
        let Some(src) = src else {
            break;
        };
        let src_aval = g.aval(src);
        if src_aval.dtype != DType::F32
            || src_aval.shape.len() < 2
            || src_aval.shape.last() != Some(&d)
        {
            break;
        }
        absorbed.push(pe);
        cur = src;
    }
    let reshape = if g.aval(cur).shape != target_shape {
        Some(target_shape)
    } else {
        None
    };
    (cur, absorbed, reshape)
}

/// Try to absorb a single-use, unpinned `FusedRow` producer of `val` (plain single-output row
/// region of row width `d`).
fn try_absorb_head_row(
    g: &Graph,
    val: ValueId,
    d: usize,
    producer: &ValueTable<Option<usize>>,
    uses: &ValueTable<usize>,
    pinned: &HashSet<ValueId>,
    claimed: &HashSet<usize>,
) -> Option<(usize, RowRegion, Vec<ValueId>, Option<usize>)> {
    let pe = producer[val]?;
    if claimed.contains(&pe) || uses[val] != 1 || pinned.contains(&val) {
        return None;
    }
    let eqn = &g.eqns()[pe];
    let OpKind::FusedRow(region) = &eqn.op else {
        return None;
    };
    if !region.side_outputs.is_empty()
        || region.has_post_ops()
        || region.narrowed_output().is_some()
    {
        return None;
    }
    let out_aval = g.aval(val);
    if out_aval.dtype != DType::F32 || out_aval.shape.len() < 2 || out_aval.shape.last() != Some(&d)
    {
        return None;
    }
    let mut ext_vals = Vec::with_capacity(eqn.inputs.len());
    let mut op_tys = Vec::with_capacity(eqn.inputs.len());
    for operand in &eqn.inputs {
        let Atom::Value(v) = operand else {
            return None;
        };
        ext_vals.push(*v);
        op_tys.push(g.aval(*v).clone());
    }
    // Must produce full rows (not a per-row scalar output).
    let row_shape = region.row_shape(&op_tys).ok().flatten()?;
    if row_shape != out_aval.shape {
        return None;
    }
    let has_reduce = region
        .steps
        .iter()
        .any(|step| matches!(step, RowStep::Reduce { .. }));
    let reduce_axis = has_reduce.then_some(region.axis);
    Some((pe, region.clone(), ext_vals, reduce_axis))
}

/// Parse one vertical chain ending at a `DynamicUpdateSlice` or `ScatterUpdate` root equation.
#[expect(
    clippy::too_many_arguments,
    reason = "chain parser threading graph-wide analysis tables"
)]
fn parse_sink_chain(
    g: &Graph,
    root_idx: usize,
    caps: &DeviceCaps,
    donation: &DonationContext,
    producer: &ValueTable<Option<usize>>,
    uses: &ValueTable<usize>,
    pinned: &HashSet<ValueId>,
    claimed: &HashSet<usize>,
) -> Option<RowArmChain> {
    let eqn = &g.eqns()[root_idx];
    let (sink, mut cur_val, d, num_rows, mut anchors) = match (&eqn.op, eqn.inputs.as_slice()) {
        (OpKind::DynamicUpdateSlice { axis }, [Atom::Value(base), Atom::Value(update), index]) => {
            if !donation.can_donate_sink(g, root_idx, *base) {
                return None;
            }
            let base_aval = g.aval(*base);
            let upd_aval = g.aval(*update);
            if !sink_dtype_supported(base_aval.dtype, caps) {
                return None;
            }
            let rank = base_aval.shape.len();
            if rank < 2 || *axis >= rank - 1 || upd_aval.shape[*axis] != 1 {
                return None;
            }
            let d = *base_aval.shape.last()?;
            if d == 0 || d > MAX_ROW_SINK_COLS {
                return None;
            }
            let rows: usize = upd_aval.shape[..rank - 1].iter().product();
            if rows == 0 || rows > MAX_ROW_SINK_ROWS {
                return None;
            }
            let mut anchors = Vec::new();
            if let Atom::Value(idx_val) = index {
                anchors.push(*idx_val);
            }
            (
                ParsedSink::WriteSlice {
                    base: *base,
                    index: *index,
                    axis: *axis,
                },
                *update,
                d,
                rows,
                anchors,
            )
        }
        (OpKind::ScatterUpdate, [Atom::Value(base), Atom::Value(src), Atom::Value(slots)]) => {
            if !donation.can_donate_sink(g, root_idx, *base) {
                return None;
            }
            let base_aval = g.aval(*base);
            let src_aval = g.aval(*src);
            if !sink_dtype_supported(base_aval.dtype, caps) {
                return None;
            }
            if base_aval.shape.len() < 2 || src_aval.shape.first() != Some(&1) {
                return None;
            }
            let d = *base_aval.shape.last()?;
            if d == 0 || d > MAX_ROW_SINK_COLS {
                return None;
            }
            let rows: usize = src_aval.shape[1..src_aval.shape.len() - 1].iter().product();
            if rows == 0 || rows > MAX_ROW_SINK_ROWS {
                return None;
            }
            (
                ParsedSink::ScatterRows {
                    base: *base,
                    slots: *slots,
                },
                *src,
                d,
                rows,
                vec![*slots],
            )
        }
        _ => return None,
    };

    let mut absorbed = vec![root_idx];
    let mut compute_stages = 1usize; // sink itself

    // Optional single-use unpinned narrowing `Cast { to: base.dtype }` right before the sink.
    let base_dtype = g.aval(sink.base()).dtype;
    if g.aval(cur_val).dtype != DType::F32 {
        let pe = producer[cur_val]?;
        if claimed.contains(&pe) || uses[cur_val] != 1 || pinned.contains(&cur_val) {
            return None;
        }
        let cast_eqn = &g.eqns()[pe];
        match (&cast_eqn.op, cast_eqn.inputs.as_slice()) {
            (OpKind::Cast { to }, [Atom::Value(src)])
                if *to == base_dtype
                    && matches!(to, DType::F16 | DType::BF16)
                    && g.aval(*src).dtype == DType::F32 =>
            {
                absorbed.push(pe);
                compute_stages += 1;
                cur_val = *src;
            }
            _ => return None,
        }
    }

    // Optional equal-numel Reshape / no-op Transpose before the sink.
    let (after_view, view_eqns, mut post_rope_reshape) =
        walk_row_views(g, cur_val, d, producer, uses, pinned, claimed);
    absorbed.extend(view_eqns);
    cur_val = after_view;

    // Optional single-use unpinned `Rope { rot }` feeding the sink.
    let mut rope = None;
    let mut pre_rope_reshape = None;
    if let Some(pe) = producer[cur_val]
        && !claimed.contains(&pe)
        && uses[cur_val] == 1
        && !pinned.contains(&cur_val)
        && let (OpKind::Rope { rot }, [Atom::Value(x), Atom::Value(cos), Atom::Value(sin)]) =
            (&g.eqns()[pe].op, g.eqns()[pe].inputs.as_slice())
        && *rot >= 2
        && rot.is_multiple_of(2)
        && *rot <= d
        && g.aval(*x).dtype == DType::F32
        && g.aval(*cos).dtype == DType::F32
        && g.aval(*sin).dtype == DType::F32
    {
        absorbed.push(pe);
        compute_stages += 1;
        anchors.push(*cos);
        anchors.push(*sin);
        rope = Some(ParsedRope {
            cos: *cos,
            sin: *sin,
            rot: *rot,
        });
        let (x_origin, pre_views, pre_rs) =
            walk_row_views(g, *x, d, producer, uses, pinned, claimed);
        absorbed.extend(pre_views);
        pre_rope_reshape = pre_rs;
        cur_val = x_origin;
    }

    // Optional single-use unpinned `FusedRow` producer at the head.
    let (head_row, direct_input, reduce_axis) = if let Some((pe, region, ext_vals, r_axis)) =
        try_absorb_head_row(g, cur_val, d, producer, uses, pinned, claimed)
    {
        absorbed.push(pe);
        compute_stages += 1;
        (Some((region, ext_vals)), None, r_axis)
    } else {
        // If we walked views with no Rope and no FusedRow, don't absorb standalone leading views
        // (they are already free Plan::Alias / views in the graph).
        if rope.is_none() && post_rope_reshape.is_some() {
            // Keep the already-shaped `cur_val`? No: revert the view walk if it had no
            // producer absorbed behind it, so we don't needlessly rewrite a lone `Reshape -> WriteSlice`
            // with an extra `RowStep::Reshape`.
            let view_count = absorbed.len() - usize::from(compute_stages == 2) - 1;
            if view_count > 0 {
                absorbed.truncate(absorbed.len() - view_count);
                // Re-resolve cur_val right after optional cast.
                let mut v = match eqn.inputs[1] {
                    Atom::Value(v) => v,
                    _ => unreachable!(),
                };
                if compute_stages == 2 {
                    let cast_pe = absorbed[1];
                    if let Atom::Value(src) = g.eqns()[cast_pe].inputs[0] {
                        v = src;
                    }
                }
                cur_val = v;
                post_rope_reshape = None;
            }
        }
        (None, Some(cur_val), None)
    };

    // Collect external reads (excluding donated `base`) and verify none alias `base`.
    let base_root = donation.roots[sink.base()];
    let mut ext_reads = Vec::new();
    if let Some((_, ref vals)) = head_row {
        ext_reads.extend_from_slice(vals);
    }
    if let Some(v) = direct_input {
        ext_reads.push(v);
    }
    if let Some(ref r) = rope {
        ext_reads.push(r.cos);
        ext_reads.push(r.sin);
    }
    match &sink {
        ParsedSink::WriteSlice {
            index: Atom::Value(idx),
            ..
        } => ext_reads.push(*idx),
        ParsedSink::ScatterRows { slots, .. } => ext_reads.push(*slots),
        ParsedSink::WriteSlice {
            index: Atom::Lit(_),
            ..
        } => {}
    }
    if ext_reads.iter().any(|&v| donation.roots[v] == base_root) {
        return None;
    }

    Some(RowArmChain {
        root_idx,
        out: eqn.out,
        layer: eqn.layer,
        absorbed,
        compute_stages,
        row_width: d,
        num_rows,
        reduce_axis,
        head_row,
        direct_input,
        pre_rope_reshape,
        rope,
        post_rope_reshape,
        sink: Some(sink),
        ext_reads,
        grouping_anchors: anchors,
    })
}

/// Parse one vertical chain ending at an unclaimed `OpKind::Rope { rot }` root equation.
fn parse_rope_chain(
    g: &Graph,
    root_idx: usize,
    producer: &ValueTable<Option<usize>>,
    uses: &ValueTable<usize>,
    pinned: &HashSet<ValueId>,
    claimed: &HashSet<usize>,
) -> Option<RowArmChain> {
    let eqn = &g.eqns()[root_idx];
    let (OpKind::Rope { rot }, [Atom::Value(x), Atom::Value(cos), Atom::Value(sin)]) =
        (&eqn.op, eqn.inputs.as_slice())
    else {
        return None;
    };
    let x_aval = g.aval(*x);
    if x_aval.dtype != DType::F32
        || g.aval(*cos).dtype != DType::F32
        || g.aval(*sin).dtype != DType::F32
        || x_aval.shape.len() < 2
    {
        return None;
    }
    let d = *x_aval.shape.last()?;
    if d == 0 || d > MAX_ROW_SINK_COLS || *rot < 2 || !rot.is_multiple_of(2) || *rot > d {
        return None;
    }
    let num_rows: usize = x_aval.shape[..x_aval.shape.len() - 1].iter().product();
    if num_rows == 0 || num_rows > MAX_ROW_SINK_ROWS {
        return None;
    }

    let mut absorbed = vec![root_idx];
    let mut compute_stages = 1usize; // rope itself
    let (x_origin, view_eqns, mut pre_rope_reshape) =
        walk_row_views(g, *x, d, producer, uses, pinned, claimed);

    let (head_row, direct_input, reduce_axis) = if let Some((pe, region, ext_vals, r_axis)) =
        try_absorb_head_row(g, x_origin, d, producer, uses, pinned, claimed)
    {
        absorbed.extend(view_eqns);
        absorbed.push(pe);
        compute_stages += 1;
        (Some((region, ext_vals)), None, r_axis)
    } else {
        pre_rope_reshape = None;
        (None, Some(*x), None)
    };

    let mut ext_reads = Vec::new();
    if let Some((_, ref vals)) = head_row {
        ext_reads.extend_from_slice(vals);
    }
    if let Some(v) = direct_input {
        ext_reads.push(v);
    }
    ext_reads.push(*cos);
    ext_reads.push(*sin);

    Some(RowArmChain {
        root_idx,
        out: eqn.out,
        layer: eqn.layer,
        absorbed,
        compute_stages,
        row_width: d,
        num_rows,
        reduce_axis,
        head_row,
        direct_input,
        pre_rope_reshape,
        rope: Some(ParsedRope {
            cos: *cos,
            sin: *sin,
            rot: *rot,
        }),
        post_rope_reshape: None,
        sink: None,
        ext_reads,
        grouping_anchors: vec![*cos, *sin],
    })
}

/// Build the contracted DAG given `groups` (each a list of chain indices) and check whether a
/// valid topological ordering exists. Returns `Some(topo_order)` of node ids when acyclic.
fn topo_order_contracted(
    g: &Graph,
    chains: &[RowArmChain],
    groups: &[Vec<usize>],
    donation: &DonationContext,
) -> Option<Vec<usize>> {
    let n_eqns = g.eqns().len();
    // Map each equation index to its contracted node id:
    //   0..groups.len() are grouped super-nodes;
    //   unabsorbed equations get sequential node ids starting at `groups.len()`.
    let mut eqn_to_node: Vec<Option<usize>> = vec![None; n_eqns];
    let mut group_min_idx: Vec<usize> = Vec::with_capacity(groups.len());
    for (gid, members) in groups.iter().enumerate() {
        let mut min_idx = usize::MAX;
        for &cid in members {
            for &e in &chains[cid].absorbed {
                eqn_to_node[e] = Some(gid);
                min_idx = min_idx.min(e);
            }
        }
        group_min_idx.push(min_idx);
    }
    let mut node_min_idx: Vec<usize> = group_min_idx;
    for (e, slot) in eqn_to_node.iter_mut().enumerate() {
        if slot.is_none() {
            let nid = node_min_idx.len();
            *slot = Some(nid);
            node_min_idx.push(e);
        }
    }
    let n_nodes = node_min_idx.len();
    let mut producer: ValueTable<Option<usize>> = ValueTable::filled(g.values().len(), None);
    for (e, eqn) in g.eqns().iter().enumerate() {
        producer[eqn.out] = Some(e);
    }

    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n_nodes];
    let mut indeg: Vec<usize> = vec![0; n_nodes];
    let mut edge_set: HashSet<(usize, usize)> = HashSet::new();
    let mut add_edge = |u: usize, v: usize| -> bool {
        if u == v {
            return false; // self-loop -> cycle!
        }
        if edge_set.insert((u, v)) {
            adj[u].push(v);
            indeg[v] += 1;
        }
        true
    };

    // Data dependency edges between distinct contracted nodes.
    for (e, eqn) in g.eqns().iter().enumerate() {
        let v = eqn_to_node[e].expect("every eqn mapped");
        for operand in &eqn.inputs {
            if let Atom::Value(val) = operand
                && let Some(pe) = producer[*val]
            {
                let u = eqn_to_node[pe].expect("every producer mapped");
                if u != v {
                    add_edge(u, v);
                }
            }
        }
    }

    // Anti-dependency edges for donated state bases: every external equation reading a group's
    // donated `state_base` must precede the group's super-node so the state is dead at overwrite.
    for (gid, members) in groups.iter().enumerate() {
        for &cid in members {
            if let Some(ref sink) = chains[cid].sink {
                let base_root = donation.roots[sink.base()];
                if let Some(readers) = donation.readers_of_root.get(&base_root) {
                    for &reader_eqn in readers {
                        let u = eqn_to_node[reader_eqn].expect("reader mapped");
                        if u != gid && !add_edge(u, gid) {
                            return None;
                        }
                    }
                }
            }
        }
    }

    let mut heap: BinaryHeap<Reverse<(usize, usize)>> = BinaryHeap::new();
    for (nid, &deg) in indeg.iter().enumerate() {
        if deg == 0 {
            heap.push(Reverse((node_min_idx[nid], nid)));
        }
    }
    let mut order = Vec::with_capacity(n_nodes);
    while let Some(Reverse((_, u))) = heap.pop() {
        order.push(u);
        for &v in &adj[u] {
            indeg[v] -= 1;
            if indeg[v] == 0 {
                heap.push(Reverse((node_min_idx[v], v)));
            }
        }
    }
    (order.len() == n_nodes).then_some(order)
}

/// Build the merged [`OpKind::FusedRow`] equation and its [`OpKind::SideOutput`] projections for
/// one committed group of chains.
fn build_group_equations(g: &Graph, chains: &[&RowArmChain]) -> Vec<Eqn> {
    let mut ordered: Vec<&RowArmChain> = chains.to_vec();
    ordered.sort_by_key(|c| c.root_idx);

    let mut ext_inputs: Vec<ValueId> = Vec::new();
    let mut ext_map: HashMap<ValueId, LocalId> = HashMap::new();
    let mut intern = |v: ValueId| -> LocalId {
        if let Some(&id) = ext_map.get(&v) {
            return id;
        }
        let id = LocalId::new(ext_inputs.len());
        ext_inputs.push(v);
        ext_map.insert(v, id);
        id
    };

    // Intern all external inputs first so `0..n_inputs` are fixed before step locals are numbered.
    for arm in &ordered {
        if let Some((_, ref vals)) = arm.head_row {
            for &v in vals {
                intern(v);
            }
        }
        if let Some(v) = arm.direct_input {
            intern(v);
        }
        if let Some(ref rope) = arm.rope {
            intern(rope.cos);
            intern(rope.sin);
        }
        if let Some(ref sink) = arm.sink {
            intern(sink.base());
            match sink {
                ParsedSink::WriteSlice {
                    index: Atom::Value(idx),
                    ..
                } => {
                    intern(*idx);
                }
                ParsedSink::ScatterRows { slots, .. } => {
                    intern(*slots);
                }
                ParsedSink::WriteSlice {
                    index: Atom::Lit(_),
                    ..
                } => {}
            }
        }
    }

    let n_inputs = ext_inputs.len();
    let axis = ordered
        .iter()
        .find_map(|arm| arm.reduce_axis)
        .unwrap_or_else(|| {
            let first_val = ordered[0].direct_input.unwrap_or(ordered[0].out);
            g.aval(first_val).rank().saturating_sub(1)
        });
    let mut steps: Vec<RowStep> = Vec::new();
    let mut arm_out_locals: Vec<LocalId> = Vec::with_capacity(ordered.len());

    for arm in &ordered {
        let mut cur_local = if let Some((ref head_region, ref head_vals)) = arm.head_row {
            let step_base = steps.len();
            let remap_local = |id: LocalId| -> LocalId {
                if id.index() < head_region.n_inputs {
                    ext_map[&head_vals[id.index()]]
                } else {
                    LocalId::new(n_inputs + step_base + (id.index() - head_region.n_inputs))
                }
            };
            let remap_operand = |op: &FusedOperand| -> FusedOperand {
                match op {
                    FusedOperand::Local(id) => FusedOperand::Local(remap_local(*id)),
                    other => *other,
                }
            };
            for step in &head_region.steps {
                let mapped = match step {
                    RowStep::Pointwise { op, inputs } => RowStep::Pointwise {
                        op: *op,
                        inputs: inputs.iter().map(remap_operand).collect(),
                    },
                    RowStep::Reduce { op, input } => RowStep::Reduce {
                        op: *op,
                        input: remap_operand(input),
                    },
                    RowStep::Reshape { .. }
                    | RowStep::Rope { .. }
                    | RowStep::WriteSlice { .. }
                    | RowStep::ScatterRows { .. } => {
                        unreachable!("head_row has no post-ops")
                    }
                };
                steps.push(mapped);
            }
            remap_local(head_region.output)
        } else {
            ext_map[&arm.direct_input.expect("arm has head_row or direct_input")]
        };

        if let Some(ref shape) = arm.pre_rope_reshape {
            steps.push(RowStep::Reshape {
                input: cur_local,
                shape: shape.clone(),
            });
            cur_local = LocalId::new(n_inputs + steps.len() - 1);
        }

        if let Some(ref rope) = arm.rope {
            steps.push(RowStep::Rope {
                input: cur_local,
                cos: ext_map[&rope.cos],
                sin: ext_map[&rope.sin],
                rot: rope.rot,
            });
            cur_local = LocalId::new(n_inputs + steps.len() - 1);
        }

        if let Some(ref shape) = arm.post_rope_reshape {
            steps.push(RowStep::Reshape {
                input: cur_local,
                shape: shape.clone(),
            });
            cur_local = LocalId::new(n_inputs + steps.len() - 1);
        }

        if let Some(ref sink) = arm.sink {
            match sink {
                ParsedSink::WriteSlice { base, index, axis } => {
                    let idx_operand = match index {
                        Atom::Value(v) => FusedOperand::Local(ext_map[v]),
                        Atom::Lit(s) => FusedOperand::Lit(*s),
                    };
                    steps.push(RowStep::WriteSlice {
                        base: ext_map[base],
                        update: cur_local,
                        index: idx_operand,
                        axis: *axis,
                    });
                }
                ParsedSink::ScatterRows { base, slots } => {
                    steps.push(RowStep::ScatterRows {
                        base: ext_map[base],
                        src: cur_local,
                        slots: ext_map[slots],
                    });
                }
            }
            cur_local = LocalId::new(n_inputs + steps.len() - 1);
        }

        arm_out_locals.push(cur_local);
    }

    let primary_out = ordered[0].out;
    let region = RowRegion {
        n_inputs,
        axis,
        steps,
        output: arm_out_locals[0],
        side_outputs: arm_out_locals[1..].to_vec(),
    };
    let mut eqns = Vec::with_capacity(ordered.len());
    eqns.push(Eqn {
        op: OpKind::FusedRow(region),
        inputs: ext_inputs.into_iter().map(Atom::Value).collect(),
        out: primary_out,
        layer: ordered[0].layer,
    });
    for (idx, arm) in ordered.iter().enumerate().skip(1) {
        eqns.push(Eqn {
            op: OpKind::SideOutput {
                index: idx - 1,
                ty: g.aval(arm.out).clone(),
            },
            inputs: vec![Atom::Value(primary_out)],
            out: arm.out,
            layer: arm.layer,
        });
    }
    eqns
}

/// Fuse post-projection row norms, rotary embeddings, and in-place `T = 1` state-write sinks
/// vertically and horizontally within each layer on GPU targets.
pub(crate) fn fuse_row_rotary_sinks(g: &Graph, caps: &DeviceCaps) -> Result<Graph, EditError> {
    let n_eqns = g.eqns().len();
    if n_eqns == 0 {
        return Ok(g.clone());
    }
    let mut producer: ValueTable<Option<usize>> = ValueTable::filled(g.values().len(), None);
    let mut uses: ValueTable<usize> = ValueTable::filled(g.values().len(), 0);
    for (e, eqn) in g.eqns().iter().enumerate() {
        producer[eqn.out] = Some(e);
        for operand in &eqn.inputs {
            if let Atom::Value(v) = operand {
                uses[*v] += 1;
            }
        }
    }
    let pinned: HashSet<ValueId> = g.pinned_values().collect();
    let donation = DonationContext::of(g);

    let mut claimed: HashSet<usize> = HashSet::new();
    let mut chains: Vec<RowArmChain> = Vec::new();

    // Pass 1: recognize chains rooted at DynamicUpdateSlice / ScatterUpdate sinks.
    for e in 0..n_eqns {
        if claimed.contains(&e) {
            continue;
        }
        if matches!(
            g.eqns()[e].op,
            OpKind::DynamicUpdateSlice { .. } | OpKind::ScatterUpdate
        ) && let Some(chain) =
            parse_sink_chain(g, e, caps, &donation, &producer, &uses, &pinned, &claimed)
        {
            for &abs in &chain.absorbed {
                claimed.insert(abs);
            }
            chains.push(chain);
        }
    }

    // Pass 2: recognize chains rooted at remaining unclaimed Rope equations.
    for e in 0..n_eqns {
        if claimed.contains(&e) {
            continue;
        }
        if matches!(g.eqns()[e].op, OpKind::Rope { .. })
            && let Some(chain) = parse_rope_chain(g, e, &producer, &uses, &pinned, &claimed)
        {
            for &abs in &chain.absorbed {
                claimed.insert(abs);
            }
            chains.push(chain);
        }
    }

    if chains.is_empty() {
        return Ok(g.clone());
    }
    chains.sort_by_key(|c| c.root_idx);

    // Partition chains into horizontal grouping buckets:
    // - Layered chains bucket by `(Some(layer), row_width)`.
    // - Unlayered chains (`layer == None`) bucket by `row_width` AND connected components of
    //   shared rotary/position operands (`cos`, `sin`, runtime `index`, `slots`).
    let mut buckets: Vec<Vec<usize>> = Vec::new();
    let mut layered_map: HashMap<(LayerIndex, usize), usize> = HashMap::new();
    let mut unlayered_by_width: HashMap<usize, Vec<usize>> = HashMap::new();
    for (cid, chain) in chains.iter().enumerate() {
        match chain.layer {
            Some(layer) => {
                let bidx = *layered_map
                    .entry((layer, chain.row_width))
                    .or_insert_with(|| {
                        let idx = buckets.len();
                        buckets.push(Vec::new());
                        idx
                    });
                buckets[bidx].push(cid);
            }
            None => {
                unlayered_by_width
                    .entry(chain.row_width)
                    .or_default()
                    .push(cid);
            }
        }
    }
    let mut widths: Vec<usize> = unlayered_by_width.keys().copied().collect();
    widths.sort_unstable();
    for w in widths {
        let cids = &unlayered_by_width[&w];
        // Connected components over shared grouping anchors.
        let mut parent: Vec<usize> = (0..cids.len()).collect();
        let find = |parent: &mut [usize], mut x: usize| {
            while parent[x] != x {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }
            x
        };
        let mut anchor_owner: HashMap<ValueId, usize> = HashMap::new();
        for (i, &cid) in cids.iter().enumerate() {
            for &anchor in &chains[cid].grouping_anchors {
                if let Some(&first) = anchor_owner.get(&anchor) {
                    let ra = find(&mut parent, first);
                    let rb = find(&mut parent, i);
                    if ra != rb {
                        parent[ra.max(rb)] = ra.min(rb);
                    }
                } else {
                    anchor_owner.insert(anchor, i);
                }
            }
        }
        let mut comp_map: HashMap<usize, usize> = HashMap::new();
        for (i, &cid) in cids.iter().enumerate() {
            let root = find(&mut parent, i);
            let bidx = *comp_map.entry(root).or_insert_with(|| {
                let idx = buckets.len();
                buckets.push(Vec::new());
                idx
            });
            buckets[bidx].push(cid);
        }
    }

    // Greedily build valid horizontal groups within each bucket while preserving contracted DAG
    // acyclicity and state-donation independence.
    let mut committed_groups: Vec<Vec<usize>> = Vec::new();
    for bucket in buckets {
        let mut remaining = bucket;
        while !remaining.is_empty() {
            let seed = remaining.remove(0);
            let mut group = vec![seed];
            let mut total_rows = chains[seed].num_rows;
            let mut reduce_axis = chains[seed].reduce_axis;
            let mut sink_bases: HashSet<ValueId> = chains[seed]
                .sink
                .as_ref()
                .map(|s| donation.roots[s.base()])
                .into_iter()
                .collect();

            let mut i = 0;
            while i < remaining.len() && group.len() < MAX_ARMS_PER_GROUP {
                let cand = remaining[i];
                let c = &chains[cand];
                let rows_ok = total_rows + c.num_rows <= MAX_ROW_SINK_ROWS;
                let axis_ok = match (reduce_axis, c.reduce_axis) {
                    (Some(a), Some(b)) => a == b,
                    _ => true,
                };
                let cand_base = c.sink.as_ref().map(|s| donation.roots[s.base()]);
                let base_distinct = cand_base.is_none_or(|b| !sink_bases.contains(&b));
                let no_cross_base_read = cand_base.is_none_or(|cb| {
                    group.iter().all(|&gid| {
                        chains[gid]
                            .ext_reads
                            .iter()
                            .all(|&v| donation.roots[v] != cb)
                    })
                }) && c
                    .ext_reads
                    .iter()
                    .all(|&v| !sink_bases.contains(&donation.roots[v]));

                if rows_ok && axis_ok && base_distinct && no_cross_base_read {
                    let mut trial_groups = committed_groups.clone();
                    let mut trial = group.clone();
                    trial.push(cand);
                    trial_groups.push(trial);
                    if topo_order_contracted(g, &chains, &trial_groups, &donation).is_some() {
                        group.push(cand);
                        total_rows += c.num_rows;
                        reduce_axis = reduce_axis.or(c.reduce_axis);
                        if let Some(b) = cand_base {
                            sink_bases.insert(b);
                        }
                        remaining.remove(i);
                        continue;
                    }
                }
                i += 1;
            }

            let worth_committing =
                group.len() >= 2 || (group.len() == 1 && chains[group[0]].compute_stages >= 2);
            if worth_committing {
                let mut trial_groups = committed_groups.clone();
                trial_groups.push(group.clone());
                if topo_order_contracted(g, &chains, &trial_groups, &donation).is_some() {
                    committed_groups.push(group);
                }
            }
        }
    }

    if committed_groups.is_empty() {
        return Ok(g.clone());
    }

    let Some(topo) = topo_order_contracted(g, &chains, &committed_groups, &donation) else {
        return Ok(g.clone());
    };

    // Reconstruct node -> equation(s) mapping in exact topological order.
    let mut absorbed_eqns: HashSet<usize> = HashSet::new();
    for group in &committed_groups {
        for &cid in group {
            for &e in &chains[cid].absorbed {
                absorbed_eqns.insert(e);
            }
        }
    }
    let mut node_to_single_eqn: Vec<Option<usize>> = vec![None; committed_groups.len()];
    for e in 0..n_eqns {
        if !absorbed_eqns.contains(&e) {
            node_to_single_eqn.push(Some(e));
        }
    }

    let mut new_eqns: Vec<Eqn> = Vec::with_capacity(n_eqns);
    for nid in topo {
        if nid < committed_groups.len() {
            let group_chains: Vec<&RowArmChain> = committed_groups[nid]
                .iter()
                .map(|&cid| &chains[cid])
                .collect();
            new_eqns.extend(build_group_equations(g, &group_chains));
        } else if let Some(e) = node_to_single_eqn[nid] {
            new_eqns.push(g.eqns()[e].clone());
        }
    }

    with_eqns(g, new_eqns)
}
