//! Which forms one target can store each carried state of a graph in (POOT-1274): what the residency planner
//! intersects over the devices that share a state.

use std::collections::HashMap;

use poot_graph_ir::{Graph, ValueId};

use super::{CompileError, CompileOptions, Rewrite, Target, front_end};
use crate::multi_device::residency::StoredState;
use crate::passes::kv_storage;
use crate::storage_analysis::state_buffer_storage;

/// The forms `target` can store each carried state of `g` in, in `g`'s state order, each state's own choice of
/// `target` first. `g` is taken through [`super::compile`]'s own passes up to the stored KV extent, so what a
/// cache can store is read from the equations this target's compile leaves reading it. A target that lowers no
/// limits stores every state as declared; so does every target a state that is no KV cache.
///
/// # Errors
///
/// What those passes refuse.
pub(crate) fn state_forms(
    g: &Graph,
    target: &Target,
    options: &CompileOptions,
) -> Result<Vec<Vec<StoredState>>, CompileError> {
    let prepared = front_end(g, target, options)?.pipeline;
    let graph = prepared.graph();
    let mut caches: HashMap<ValueId, Vec<usize>> = target
        .lowers(Rewrite::FitToLimits)
        .map(|lowering| kv_storage(graph, lowering.caps.dram_channels))
        .into_iter()
        .flatten()
        .map(|cache| (cache.state, cache.extras))
        .collect();
    // The passes keep every carried state under its input id.
    g.state_pairs()
        .map(|pair| {
            let declared = graph.aval(pair.input);
            let storage = state_buffer_storage(graph, pair.input, target.id())?;
            let extras = caches.remove(&pair.input).unwrap_or_else(|| vec![0]);
            Ok(extras
                .into_iter()
                .map(|extra| {
                    let mut aval = declared.clone();
                    if extra > 0 {
                        aval.shape[2] += extra;
                    }
                    StoredState { aval, storage }
                })
                .collect())
        })
        .collect()
}
