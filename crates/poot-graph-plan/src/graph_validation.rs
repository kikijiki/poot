//! Graph-structure, execution-lane, and validation-packet admission checks.

use crate::Capability;
use crate::compile::{ExpertIdsError, ExpertIdsGap};
use crate::passes as transform;
use poot_graph_ir::{
    Atom, ContractionRows, ExpertRows, Graph, IndexRange, OpKind, ValidationPacketLayout, ValueId,
    value_ranges,
};

/// One graph value copied into the canonical validation packet.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ValidationPacketSource {
    /// The graph value whose lanes are copied into the packet.
    pub value: ValueId,
    /// Index of the packet lane the value's first element lands in.
    pub first_lane: usize,
    /// How many packet lanes the value occupies.
    pub lane_count: usize,
}

/// Backend-neutral, declaration-ordered packet layout and source plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ValidationPacketPlan {
    /// The canonical packet layout: which declared validation output sits in which lane range.
    pub layout: ValidationPacketLayout,
    /// One source per packet-resident value, in declaration order.
    pub sources: Vec<ValidationPacketSource>,
}

/// Card 259: is this flash-attention op's mask per head (one bias row/plane per query head, which ALiBi
/// needs) or the broadcast single row/plane every non-ALiBi caller passes? Read off the mask tensor's
/// shape, `[B, Hm, ..]`: `Hm == 1` is broadcast, `Hm == Hq` is per-head, anything else is a shape error
/// (a typed [`Capability::MaskHeadAxis`], never a misread hot shared path).
///
/// The CPU oracle needs no copy of this rule: it evaluates the flash op from its decomposition, whose
/// additive mask broadcasts over the head axis exactly when `Hm == 1` (Card 556). The four flash
/// lowering arms turn the answer into element strides: a metadata word for the imported kernels, a
/// baked constant for the synthesized ones.
pub(crate) fn flash_mask_per_head(mask_shape: &[usize], hq: usize) -> Result<bool, Capability> {
    let hm = mask_shape.get(1).copied().unwrap_or(1);
    if hm == 1 {
        Ok(false)
    } else if hm == hq {
        Ok(true)
    } else {
        Err(Capability::MaskHeadAxis {
            shape: mask_shape.to_vec(),
            heads: hq,
        })
    }
}

/// Refuse every indexed contraction of `g` whose ids are not proven in `[0, E)` (POOT-1119), by the ranges
/// and guard witnesses the graph itself carries.
///
/// The ids consumers of an input graph are `IndexedMatMul` (`[x, w, ids]`, `E` the extent of `w`) and
/// `PackedContraction { rows: Indexed { experts } }` (`[x, ids, carriers..]`). A `ContractionEpilogue` over an
/// indexed head is built by the fuse pass after this check from one of those two, never traced.
pub(crate) fn refuse_unproven_expert_ids(g: &Graph) -> Result<(), ExpertIdsError> {
    let facts = value_ranges(g);
    for eqn in g.eqns() {
        let (ids, experts) = match (&eqn.op, eqn.inputs.as_slice()) {
            (
                OpKind::IndexedMatMul {
                    rows: ExpertRows::PerRow,
                    ..
                },
                [_, Atom::Value(weight), Atom::Value(ids)],
            ) => (*ids, g.aval(*weight).shape.first().copied().unwrap_or(0)),
            (
                OpKind::PackedContraction {
                    rows:
                        ContractionRows::Indexed {
                            experts,
                            rows: ExpertRows::PerRow,
                        },
                    ..
                },
                [_, Atom::Value(ids), ..],
            ) => (*ids, *experts),
            (
                OpKind::IndexedMatMul { .. }
                | OpKind::PackedContraction {
                    rows: ContractionRows::Indexed { .. },
                    ..
                },
                [_, _, Atom::Value(_)] | [_, Atom::Value(_), ..],
            ) => continue,
            (
                OpKind::IndexedMatMul { .. }
                | OpKind::PackedContraction {
                    rows: ContractionRows::Indexed { .. },
                    ..
                },
                operands,
            ) => {
                unreachable!(
                    "equation {}: {} has operands {operands:?}; infer gives its weight and ids a rank, \
                 so a literal there fails validation",
                    eqn.out,
                    eqn.op.name()
                )
            }
            _ => continue,
        };
        let proven = facts[ids].unwrap_or(IndexRange::I32);
        let refusal = |gap| ExpertIdsError {
            eqn: eqn.out,
            op: eqn.op.name(),
            ids,
            experts,
            proven,
            gap,
        };
        if !IndexRange::below(experts).is_some_and(|valid| proven.within(&valid)) {
            return Err(refusal(ExpertIdsGap::OutOfRange));
        }
        if let Some(guard) = transform::first_unobserved_clamp(g, &facts, ids) {
            return Err(refusal(ExpertIdsGap::UnobservedGuard { guard }));
        }
    }
    Ok(())
}
