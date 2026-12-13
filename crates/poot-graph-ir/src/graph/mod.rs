//! The flat SSA graph: a value table + ordered eqns (the open-form jaxpr analog: binders + body, no data).

use std::borrow::Cow;
use std::collections::HashSet;
use std::fmt;
use std::num::NonZeroU32;

use poot_tensor::HostTensor;

use crate::computed_table::TableConst;
use crate::error::GraphValidationError;
use crate::op::OpKind;
use crate::range::{IndexRange, ValueBound};
use crate::types::{DType, Operands, Scalar, TensorType};
use crate::weight_ref::WeightRef;

mod check;
mod display;
mod edit;
mod ids;
mod layers;
mod meta;
mod slot;
mod state;
mod storage;
mod validation;

pub use edit::*;
pub use ids::*;
pub use layers::*;
pub use meta::*;
pub use slot::*;
pub use state::*;
pub use storage::*;
pub use validation::*;

/// A flat SSA primitive tensor-op graph.
///
/// A `Graph` is always well formed: its tables are private, so the only ways to obtain one are
/// [`Builder::finish`](crate::Builder::finish) and [`GraphEdit::commit`], and both check the whole
/// graph first (SSA order, operand and output types, binding and state tables, one result, bounded
/// F32 witnesses). A pass or executor that holds a `Graph` need not re-validate it, and cannot
/// change it in place: it edits through [`Graph::edit`], and the result is checked again.
///
/// ```compile_fail,E0616
/// use poot_graph_ir::{Builder, Graph, TensorType};
///
/// let b = Builder::new();
/// let out = b.constant("out", TensorType::f32([1]));
/// let graph: Graph = b.finish(out).unwrap();
/// let _ = graph.outputs;
/// ```
///
/// ```compile_fail,E0616
/// use poot_graph_ir::{Builder, Graph, TensorType};
///
/// let b = Builder::new();
/// let out = b.constant("out", TensorType::f32([1]));
/// let mut graph: Graph = b.finish(out).unwrap();
/// graph.eqns.clear();
/// ```
///
/// ```compile_fail,E0599
/// use poot_graph_ir::Graph;
///
/// let _ = Graph::default();
/// ```
#[derive(Clone, Debug)]
pub struct Graph {
    values: ValueTable<ValueMeta>,
    /// All input binders (consts + slots), in declaration order.
    inputs: Vec<ValueId>,
    /// The subset of `inputs` that are constants (weights/tables), for binding at close.
    consts: Vec<ValueId>,
    /// The per-token-varying inputs and their slot kind.
    slots: Vec<(ValueId, Slot)>,
    eqns: Vec<Eqn>,
    /// Every published value: one [`OutputKind::Result`], then witnesses, exports and carried-state
    /// next values, each in declaration order within its kind.
    outputs: Vec<GraphOutput>,
}

impl Graph {
    /// The table of every value's [`ValueMeta`], addressed by [`ValueId`].
    pub fn values(&self) -> &ValueTable<ValueMeta> {
        &self.values
    }

    /// All input binders (consts + slots), in declaration order.
    pub fn inputs(&self) -> &[ValueId] {
        &self.inputs
    }

    /// The subset of [`Graph::inputs`] that are constants (weights/tables), for binding at close.
    pub fn consts(&self) -> &[ValueId] {
        &self.consts
    }

    /// The per-token-varying inputs and their slot kind.
    pub fn slots(&self) -> &[(ValueId, Slot)] {
        &self.slots
    }

    /// The equations in SSA order: each reads only inputs and the outputs of earlier equations.
    pub fn eqns(&self) -> &[Eqn] {
        &self.eqns
    }

    /// The primary result (the next-token logits).
    pub fn result(&self) -> ValueId {
        self.outputs
            .iter()
            .find(|output| output.kind == OutputKind::Result)
            .map(|output| output.value)
            .expect("a Graph always has one Result output: `check` refuses a draft without one")
    }

    /// Validation witnesses in declaration order.
    pub fn witnesses(&self) -> impl Iterator<Item = Witness<'_>> + '_ {
        self.outputs.iter().filter_map(|output| match &output.kind {
            OutputKind::Witness { id, name } => Some(Witness {
                id: *id,
                name,
                value: output.value,
            }),
            _ => None,
        })
    }

    /// Values handed to other stages, each a liveness root that [`GraphEdit::remap_results`]
    /// rewrites. Empty for a graph that is not one stage of a split program.
    pub fn exports(&self) -> impl Iterator<Item = Export> + '_ {
        self.outputs.iter().filter_map(|output| match &output.kind {
            OutputKind::Export(id) => Some(Export {
                id: *id,
                value: output.value,
            }),
            _ => None,
        })
    }

    /// The carried-state pairs `(state_in, state_out)` in declaration order: `state_in` is a
    /// `Storage::State` input binder and `state_out` a produced (or pass-through) value of
    /// identical type. The executor feeds each cache buffer in as `state_in` and overwrites it with
    /// `state_out`. Empty for stateless graphs.
    pub fn state(&self) -> impl Iterator<Item = (ValueId, ValueId)> + '_ {
        self.outputs.iter().filter_map(|output| match output.kind {
            OutputKind::StateNext { input } => Some((input, output.value)),
            _ => None,
        })
    }

    /// The one tag query: where each decoder layer's equations sit. The tagged region (first to
    /// last tagged equation) must hold no untagged equation and one run per layer id, `0, 0, .., 1,
    /// 1, ..` in order; untagged equations before it (preamble) and after it (head) are expected and
    /// belong to no run. A graph with no tags has zero layers.
    pub fn layer_runs(&self) -> Result<LayerRuns, LayerTagError> {
        let tags: Vec<Option<LayerIndex>> = self.eqns.iter().map(|eqn| eqn.layer).collect();
        let (Some(first), Some(last)) = (
            tags.iter().position(Option::is_some),
            tags.iter().rposition(Option::is_some),
        ) else {
            return Ok(LayerRuns {
                layers: 0,
                runs: Vec::new(),
            });
        };
        let mut runs: Vec<std::ops::Range<usize>> = Vec::new();
        for (equation, tag) in tags.iter().enumerate().take(last + 1).skip(first) {
            let Some(LayerIndex(layer)) = *tag else {
                return Err(LayerTagError::Untagged { equation });
            };
            let current = runs.len().checked_sub(1);
            if current == Some(layer) {
                runs[layer].end = equation + 1;
                continue;
            }
            let next = runs.len();
            if layer != next {
                return Err(LayerTagError::NonContiguous {
                    equation,
                    layer,
                    expected: match current {
                        Some(current) if layer < current => current,
                        _ => next,
                    },
                });
            }
            runs.push(equation..equation + 1);
        }
        Ok(LayerRuns {
            layers: runs.len(),
            runs,
        })
    }

    /// The layer tags never run backwards: reading the tagged equations in order, a tag is never below an
    /// earlier one, so each layer's equations are one run of the tagged sequence. An untagged equation (one
    /// a transform synthesized between two layers' equations) and a stage graph that starts at a later layer
    /// are both valid; [`Graph::layer_runs`] is the stricter query a layer cut asks of a whole model graph.
    fn check_layer_order(&self) -> Result<(), LayerOrderError> {
        let mut previous: Option<usize> = None;
        for (equation, eqn) in self.eqns.iter().enumerate() {
            let Some(LayerIndex(layer)) = eqn.layer else {
                continue;
            };
            if let Some(previous) = previous
                && layer < previous
            {
                return Err(LayerOrderError {
                    equation,
                    layer,
                    previous,
                });
            }
            previous = Some(layer);
        }
        Ok(())
    }

    /// The abstract type of `id`. Panics when `id` is not a value of this graph.
    pub fn aval(&self, id: ValueId) -> &TensorType {
        &self.values[id].aval
    }
    /// The [`ValueMeta`] of `id`. Panics when `id` is not a value of this graph.
    pub fn meta(&self, id: ValueId) -> &ValueMeta {
        &self.values[id]
    }

    /// `id`'s structured [`InputKey`], or `None` when `id` is not an input binder
    /// ([`Storage::Device`]), an input binder with no declared name (`Const`/`State`), or a `Slot`
    /// value a caller assembled directly instead of through [`crate::builder::Builder`] (so
    /// [`ValueMeta::key`] was never set - a malformed or synthetic graph, never a real trace).
    /// Reads [`ValueMeta::key`] as `Builder` stored it; never re-derives it by parsing
    /// [`ValueMeta::name`] (R466-013).
    pub(crate) fn input_key(&self, id: ValueId) -> Option<InputKey> {
        let meta = self.meta(id);
        match meta.storage {
            Storage::Const => meta.name().map(|name| InputKey::Const(name.into_owned())),
            Storage::Computed(_) => None,
            Storage::State => meta.name().map(|name| InputKey::State(name.into_owned())),
            Storage::Slot(_) => meta.slot_key().cloned().map(InputKey::Slot),
            Storage::Device => None,
        }
    }

    /// `input`'s declared [`StateRole`], or `None` when `input` is not a `Storage::State` value.
    pub fn state_role(&self, input: ValueId) -> Option<StateRole> {
        self.values.get(input).and_then(|meta| meta.state_role)
    }

    /// [`Graph::state`]'s pairs, each with its input's declared [`StateRole`] read from
    /// [`ValueMeta::state_role`]. A graph gives every pair a role (the edit check rejects a
    /// `Storage::State` input with none).
    pub fn state_pairs(&self) -> impl Iterator<Item = StatePair> + '_ {
        self.state().map(move |(input, output)| StatePair {
            input,
            output,
            role: self.state_role(input).unwrap_or(StateRole::Recurrent),
        })
    }

    /// The values a caller can observe: the result, the witnesses and the exports.
    pub fn observable_values(&self) -> impl Iterator<Item = ValueId> + '_ {
        std::iter::once(self.result())
            .chain(self.witnesses().map(|witness| witness.value))
            .chain(self.exports().map(|export| export.value))
    }

    /// The values that must stay alive for the graph to be complete: every observable value and the next value of each carried-state pair.
    pub fn liveness_roots(&self) -> impl Iterator<Item = ValueId> + '_ {
        self.observable_values()
            .chain(self.state().map(|(_, output)| output))
    }

    /// The liveness roots plus every `State` input binder: the values that must survive any rewrite.
    pub fn pinned_values(&self) -> impl Iterator<Item = ValueId> + '_ {
        self.liveness_roots()
            .chain(self.state().map(|(input, _)| input))
    }

    /// Open this graph for editing. The returned draft is a copy: nothing changes until
    /// [`GraphEdit::commit`] checks it and returns the new graph.
    pub fn edit(&self) -> GraphEdit {
        self.clone().into_edit()
    }

    /// Open this graph for editing, consuming it. See [`Graph::edit`].
    pub(crate) fn into_edit(self) -> GraphEdit {
        let interface = Interface {
            result: self.aval(self.result()).clone(),
            witnesses: self
                .witnesses()
                .map(|witness| (witness.id, witness.name.to_owned()))
                .collect(),
            exports: self.exports().map(|export| export.id).collect(),
            state_inputs: self.state().map(|(input, _)| input).collect(),
        };
        GraphEdit {
            draft: self,
            interface: Some(interface),
        }
    }

    /// Open this graph as the start of a new program: the draft has every table of this graph and no
    /// baseline, so it may publish a different result (a sampler suffix over the logits) and is
    /// checked for well-formedness only. A rewrite that must preserve what the graph computes uses
    /// [`Graph::edit`].
    pub(crate) fn into_draft(self) -> GraphEdit {
        GraphEdit {
            draft: self,
            interface: None,
        }
    }
}

#[cfg(test)]
mod tests;
