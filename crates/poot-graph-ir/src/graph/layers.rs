//! Layer tags and their ordering errors.

/// A decoder-layer tag on an equation: the layer whose loop emitted it, as reported by
/// [`crate::Builder::layer_scope`].
///
/// Layer tags are the graph-side image of a layer-pipeline placement: a placement records
/// `after_layer` cuts between devices, and the stage split maps those cuts onto this graph through
/// the tag ([`Graph::layer_runs`](crate::Graph::layer_runs) is the one query),
/// so no caller has to infer a layer from a name. `None` means "emitted outside any layer scope" -
/// the graph-wide preamble (slots, guards, masks), the head, or an equation a transform
/// synthesized. The tag is data, not semantics: an evaluator or planner that does not split by
/// layer ignores it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct LayerIndex(pub usize);

/// The equation range of every decoder layer of a graph, as [`Graph::layer_runs`](crate::Graph::layer_runs) reads it from the
/// [`LayerIndex`] tags.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerRuns {
    /// Number of layers: the tagged region holds layer ids `0..layers`. Zero for a graph with no
    /// layer tags.
    pub layers: usize,
    /// One `[start, end)` equation range per layer, in layer order; `runs.len() == layers`.
    pub runs: Vec<std::ops::Range<usize>>,
}

/// Why a graph's layer tags are not one run per layer in order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum LayerTagError {
    /// An equation without a layer tag sits between the first and last tagged equations.
    #[error(
        "equation {equation} is untagged between the first and last layer-tagged equation; a \
         layer-cut split will not guess which side it belongs to"
    )]
    Untagged {
        /// The index of the untagged equation.
        equation: usize,
    },
    /// Layer tags are not one contiguous run per layer in ascending order.
    #[error(
        "equation {equation} is tagged layer {layer}, breaking the one-run-per-layer order the \
         layer cuts map onto (expected layer {expected})"
    )]
    NonContiguous {
        /// The index of the equation that breaks the order.
        equation: usize,
        /// The layer it is tagged with.
        layer: usize,
        /// The layer the order required at that point.
        expected: usize,
    },
}

/// A tagged equation follows one tagged with a later layer, so a layer's equations are not one run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error(
    "equation {equation} is tagged layer {layer} after an equation tagged layer {previous}: a \
     layer's equations must not follow a later layer's"
)]
pub struct LayerOrderError {
    /// The index of the equation that breaks the order.
    pub equation: usize,
    /// The layer it is tagged with.
    pub layer: usize,
    /// The latest layer an earlier equation is tagged with.
    pub previous: usize,
}
