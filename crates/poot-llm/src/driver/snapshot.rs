//! Promotion and chain rollback of recurrent state for speculative decoding (POOT-631, POOT-647,
//! POOT-1107).
//!
//! A recurrent value cannot be rewound by moving a cursor: folding a token in is not invertible.
//! Two state-only graphs, built from a program's carried-state schema and compiled into the same
//! executable so they share buffers by name and aval, settle recurrent state without replaying a
//! model forward pass:
//!
//! - **Per-position promotion** ([`promote_entry`], [`ModelRole::Promote`](super::ModelRole)):
//!   every target verify window emits its pre-final post-token recurrent states into `<name>@pos`
//!   (`[rows, k, ..row_shape]`) and its final position into live `<name>` (`[rows, ..row_shape]`).
//!   A full-accept round keeps live `<name>` with zero extra dispatches; a round in which any row
//!   rejects a draft promotes each rejecting row's accepted slot (`kept - 1` in `0..k`) into live
//!   `<name>` and keeps every other row's live state in one gather:
//!   `s' = Gather(Reshape(Concat1(Reshape(s, [rows, 1, ..]), s@pos), [rows * (1 + k), ..]), idx)`.
//! - **MTP chain snapshot and restore** ([`snapshot_entries`], [`ModelRole::Snapshot`](super::ModelRole)
//!   and [`ModelRole::Restore`](super::ModelRole)): when an MTP `draft` program carries recurrent
//!   state of its own, its width-1 proposal chain steps fold unverified tokens over recycled hidden
//!   states, so `propose_mtp` snapshots the chaining slots into `<name>@snap` before chaining and
//!   restores them after (`mtp_catch_up` then advances over the verified hidden states).
//!
//! Only `StateRole::Recurrent` pairs are covered: positional KV and `StateRole::Handoff` carries
//! need no rollback. The side a graph does not write is an alias pair `(x, x)`, which validates and
//! copies nothing.

use poot_graph_ir::{
    Builder, BuilderError, Graph, Slot, SlotKey, StateRole, TensorType, TraceLimits, Traced,
    ValueId,
};
use poot_models::components::standard::recurrent_pos_name;
use poot_models::model::RecurrentCarry;
use poot_tensor::DType;

/// The tag of the row-index activation slot.
const ROW_INDEX_TAG: &str = "state_rows";

/// The key the row index binds by.
pub(super) fn row_index_slot() -> SlotKey {
    SlotKey::new(Slot::Activation, Some(ROW_INDEX_TAG))
}

/// Why a state-settlement graph over a program's carried state cannot be built. The driver checks
/// every state pair's row axis before it moves rows; these are the typed causes when that check was
/// not enough.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum RowGraphError {
    /// The program carries no state value with a leading row axis.
    #[error("the decode program carries no state with a row axis")]
    NoState,
    /// A carried state input has no name to key a state buffer by.
    #[error("a carried state input at value {value} carries no name")]
    UnnamedState {
        /// The unnamed state input's value id.
        value: ValueId,
    },
    /// A state value's row axis is not the program's row count.
    #[error("state {name:?} has row axis {found:?} where the program's is {rows}")]
    RowAxis {
        /// The state's name.
        name: String,
        /// The row count the program has.
        rows: usize,
        /// The row axis found, `None` when the state has no row axis.
        found: Option<usize>,
    },
    /// The graph builder refused an equation.
    #[error(transparent)]
    Build(#[from] BuilderError),
}

/// The shadow of the carried state value `name`.
fn shadow_name(name: &str) -> String {
    format!("{name}@snap")
}

/// One carried recurrent value of a decode program.
struct Carried {
    name: String,
    aval: TensorType,
}

/// Collect the carried `StateRole::Recurrent` values of `schema` (a single-token program) and their
/// common leading row extent, or `None` when the program carries no recurrent state.
fn collect_recurrent(schema: &Graph) -> Result<Option<(Vec<Carried>, usize)>, RowGraphError> {
    let mut carried: Vec<Carried> = Vec::new();
    for pair in schema
        .state_pairs()
        .filter(|pair| pair.role == StateRole::Recurrent)
    {
        let meta = schema.meta(pair.input);
        let name = meta
            .name()
            .ok_or(RowGraphError::UnnamedState { value: pair.input })?
            .into_owned();
        carried.push(Carried {
            name,
            aval: meta.aval.clone(),
        });
    }
    let Some(rows) = carried
        .first()
        .and_then(|value| value.aval.shape.first().copied())
    else {
        return Ok(None);
    };
    for value in &carried {
        if value.aval.shape.first() != Some(&rows) {
            return Err(RowGraphError::RowAxis {
                name: value.name.clone(),
                rows,
                found: value.aval.shape.first().copied(),
            });
        }
    }
    Ok(Some((carried, rows)))
}

/// The per-position promotion graph over the `Recurrent` pairs of `schema` (a target decode
/// program) for `carry` (`k` pre-final draft-position slots per row), or `None` when `schema`
/// carries no recurrent state.
///
/// For each recurrent state `<name>` (`[rows, ..row_shape]`) and its emitted slot buffer
/// `<name>@pos` (`[rows, positions, ..row_shape]`), row `r`'s live state becomes either its own
/// live row (`idx[r] = r * (1 + positions)`) or emitted position `p` (`idx[r] = r * (1 + positions)
/// + 1 + p`), selected by [`promote_rows`].
pub(super) fn promote_entry(
    schema: &Graph,
    carry: RecurrentCarry,
    limits: TraceLimits,
) -> Result<Option<Graph>, RowGraphError> {
    let Some((carried, rows)) = collect_recurrent(schema)? else {
        return Ok(None);
    };
    let positions = carry.positions.get();
    let stride = 1 + positions;
    let b = Builder::new(limits);
    let index: Traced = b.slot_named(
        Slot::Activation,
        ROW_INDEX_TAG,
        TensorType::new(vec![rows], DType::I32),
    )?;
    let mut pairs = Vec::with_capacity(2 * carried.len());
    let mut last = None;
    for value in &carried {
        let row_tail = &value.aval.shape[1..];
        let live = b.state_input(&value.name, value.aval.clone(), StateRole::Recurrent)?;

        let mut pos_shape = Vec::with_capacity(2 + row_tail.len());
        pos_shape.push(rows);
        pos_shape.push(positions);
        pos_shape.extend_from_slice(row_tail);
        let emitted = b.state_input(
            &recurrent_pos_name(&value.name),
            TensorType::new(pos_shape, value.aval.dtype),
            StateRole::Recurrent,
        )?;

        let mut live_slot_shape = Vec::with_capacity(2 + row_tail.len());
        live_slot_shape.push(rows);
        live_slot_shape.push(1);
        live_slot_shape.extend_from_slice(row_tail);
        let live_slot = b.reshape(live, live_slot_shape)?;
        let table = b.concat(1, &[live_slot, emitted])?;

        let mut flat_shape = Vec::with_capacity(1 + row_tail.len());
        flat_shape.push(rows * stride);
        flat_shape.extend_from_slice(row_tail);
        let flat = b.reshape(table, flat_shape)?;
        let promoted = b.gather(flat, 0, index)?;

        pairs.push((live, promoted));
        pairs.push((emitted, emitted));
        last = Some(promoted);
    }
    let Some(last) = last else {
        return Err(RowGraphError::NoState);
    };
    Ok(Some(b.finish(
        poot_graph_ir::Outputs::new(last).with_state(&pairs),
    )?))
}

/// The row index of a promotion over `rows` sequence slots with `positions` emitted pre-final
/// slots per row: each `(slot, accepted)` in `promotions` (`accepted < positions`) selects emitted
/// slot `accepted` (`slot * (1 + positions) + 1 + accepted`), and every other slot keeps its live
/// row (`slot * (1 + positions)`).
pub(super) fn promote_rows(
    rows: usize,
    positions: usize,
    promotions: &[(usize, usize)],
) -> Vec<i32> {
    let stride = 1 + positions;
    let mut index: Vec<i32> = (0..rows).map(|r| (r * stride) as i32).collect();
    for &(slot, accepted) in promotions {
        debug_assert!(
            accepted < positions,
            "promoted slot {accepted} must lie in 0..{positions}"
        );
        index[slot] = (slot * stride + 1 + accepted) as i32;
    }
    index
}

/// The two graphs of an MTP chain's recurrent-state rollback.
pub(super) struct SnapshotEntries {
    /// Copy the rows `idx` names from live state into the shadow set.
    pub(super) snapshot: Graph,
    /// Copy the rows `idx` names from the shadow set back into live state.
    pub(super) restore: Graph,
}

/// The snapshot and restore graphs over the `Recurrent` pairs of `schema`, or `None` for a program
/// that carries no recurrent state.
pub(super) fn snapshot_entries(
    schema: &Graph,
    limits: TraceLimits,
) -> Result<Option<SnapshotEntries>, RowGraphError> {
    let Some((carried, rows)) = collect_recurrent(schema)? else {
        return Ok(None);
    };
    Ok(Some(SnapshotEntries {
        snapshot: copy_graph(&carried, rows, Copy::LiveToShadow, limits)?,
        restore: copy_graph(&carried, rows, Copy::ShadowToLive, limits)?,
    }))
}

/// Which way a copy graph moves rows.
#[derive(Clone, Copy)]
enum Copy {
    LiveToShadow,
    ShadowToLive,
}

fn copy_graph(
    carried: &[Carried],
    rows: usize,
    direction: Copy,
    limits: TraceLimits,
) -> Result<Graph, RowGraphError> {
    let b = Builder::new(limits);
    let index: Traced = b.slot_named(
        Slot::Activation,
        ROW_INDEX_TAG,
        TensorType::new(vec![rows], DType::I32),
    )?;
    let mut pairs = Vec::with_capacity(2 * carried.len());
    let mut last = None;
    for value in carried {
        let live = b.state_input(&value.name, value.aval.clone(), StateRole::Recurrent)?;
        let shadow = b.state_input(
            &shadow_name(&value.name),
            value.aval.clone(),
            StateRole::Recurrent,
        )?;
        let copied = match direction {
            Copy::LiveToShadow => {
                let copied = b.gather(b.concat(0, &[shadow, live])?, 0, index)?;
                pairs.push((live, live));
                pairs.push((shadow, copied));
                copied
            }
            Copy::ShadowToLive => {
                let copied = b.gather(b.concat(0, &[live, shadow])?, 0, index)?;
                pairs.push((live, copied));
                pairs.push((shadow, shadow));
                copied
            }
        };
        last = Some(copied);
    }
    let Some(last) = last else {
        return Err(RowGraphError::NoState);
    };
    Ok(b.finish(poot_graph_ir::Outputs::new(last).with_state(&pairs))?)
}

/// The row index of a copy: `slots` take their row from the source, every other row keeps its own.
/// `rows` is the graph's row axis.
pub(super) fn copy_rows(rows: usize, slots: &[usize]) -> Vec<i32> {
    let mut index: Vec<i32> = (0..rows as i32).collect();
    for &slot in slots {
        index[slot] = (rows + slot) as i32;
    }
    index
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `copy_rows` names the source row (`rows + slot`) of a copied slot and keeps every other row.
    #[test]
    fn a_copied_slot_takes_its_source_row_and_the_rest_keep_theirs() {
        assert_eq!(copy_rows(4, &[1, 3]), [0, 5, 2, 7]);
        assert_eq!(copy_rows(3, &[]), [0, 1, 2]);
    }

    /// `promote_rows` selects each promoted slot's accepted position (`slot * (1 + k) + 1 + a`) and
    /// leaves unpromoted slots on their live row (`slot * (1 + k)`).
    #[test]
    fn a_promoted_slot_takes_its_accepted_position_and_the_rest_keep_live() {
        // 4 sequence slots, k = 3 emitted slots -> stride 4:
        // slot 0 keeps live (0), slot 1 promotes a=0 (4+1=5), slot 2 keeps live (8),
        // slot 3 promotes a=2 (12+1+2=15).
        assert_eq!(promote_rows(4, 3, &[(1, 0), (3, 2)]), [0, 5, 8, 15]);
        assert_eq!(promote_rows(3, 2, &[]), [0, 3, 6]);
    }
}
