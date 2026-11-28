//! Snapshot and restore of recurrent state: the rollback a speculative round needs on a model whose
//! rejected draft tokens were folded into state (POOT-631's accepted design, POOT-647).
//!
//! A recurrent value cannot be rolled back by position: folding a token in is not invertible. A round
//! therefore copies the rows it verifies into a shadow state set before the window runs, and a partial
//! accept copies them back and replays the kept tokens. Both copies are graphs built from the decode
//! program's state schema, compiled into the executable the rows run on, so they share buffers with the
//! decode entries by name and aval:
//!
//! - snapshot: `s@snap' = Gather(Concat0(s@snap, s), idx)`
//! - restore: `s' = Gather(Concat0(s, s@snap), idx)`
//!
//! `idx` is the row-index activation slot [`ROW_INDEX_TAG`] (I32, `[rows]`): `r` keeps row `r` of the
//! destination, `rows + r` takes row `r` of the source. Only `StateRole::Recurrent` pairs are covered:
//! positional KV needs no restore, since a write beyond the committed position is overwritten or masked.
//! The side a graph does not write is an alias pair `(x, x)`, which validates and copies nothing.

use poot_graph_ir::{
    Builder, BuilderError, Graph, Slot, SlotKey, StateRole, TensorType, TraceLimits, Traced,
    ValueId,
};
use poot_tensor::DType;

/// The tag of the row-index activation slot.
const ROW_INDEX_TAG: &str = "state_rows";

/// The key the row index binds by.
pub(super) fn row_index_slot() -> SlotKey {
    SlotKey::new(Slot::Activation, Some(ROW_INDEX_TAG))
}

/// Why a snapshot graph over a decode program's carried state cannot be built. The driver checks every
/// state pair's row axis before it copies rows; these are the typed causes when that check was not enough.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum RowGraphError {
    /// The decode program carries no state value with a leading row axis.
    #[error("the decode program carries no state with a row axis")]
    NoState,
    /// A carried state input has no name to key a snapshot by.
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

/// The two graphs of a round's rollback.
pub(super) struct SnapshotEntries {
    /// Copy the rows `idx` names from live state into the shadow set.
    pub(super) snapshot: Graph,
    /// Copy the rows `idx` names from the shadow set back into live state.
    pub(super) restore: Graph,
}

/// The snapshot and restore graphs over the `Recurrent` pairs of `schema` (a decode program), or `None`
/// for a program that carries no recurrent state. Refused when the recurrent values disagree on their
/// row axis; the driver checks every state pair's row axis before it compiles the program.
pub(super) fn snapshot_entries(
    schema: &Graph,
    limits: TraceLimits,
) -> Result<Option<SnapshotEntries>, RowGraphError> {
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
}
