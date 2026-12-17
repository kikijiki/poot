//! `quantize_activations` (POOT-1762, FR-004, SC-003): insert at most one
//! [`OpKind::QuantizeActivationQ8_1`] equation per distinct source activation [`ValueId`] and
//! rewrite every `OperandPrecision::QuantizedActivation(ActivationQuant::Q8_1)` reader
//! (`PackedContraction`, `ContractionEpilogue`, `SiblingContraction`) to consume the shared
//! `DType::I32` `Q8_1` value.
//!
//! Also deduplicates pre-existing `OpKind::QuantizeActivationQ8_1` equations sharing the same
//! source activation `ValueId`, making the pass idempotent.

use std::collections::HashMap;

use poot_graph_ir::{
    ActivationQuant, Atom, EditError, Eqn, Graph, GraphEdit, OpKind, OperandPrecision, Storage,
    TensorType, ValueId, ValueMeta, q8_1_row_words,
};
use poot_tensor::DType;

/// Whether `op` is a `Q8_1` reader whose operand 0 is a planar-row `I32` `Q8_1` activation.
fn is_q8_1_reader(op: &OpKind) -> bool {
    matches!(
        op,
        OpKind::PackedContraction {
            precision: OperandPrecision::QuantizedActivation(ActivationQuant::Q8_1),
            ..
        } | OpKind::ContractionEpilogue {
            head: poot_graph_ir::ContractionHead::Packed {
                precision: OperandPrecision::QuantizedActivation(ActivationQuant::Q8_1),
                ..
            },
            ..
        } | OpKind::SiblingContraction {
            precision: OperandPrecision::QuantizedActivation(ActivationQuant::Q8_1),
            ..
        }
    )
}

/// Insert at most one `OpKind::QuantizeActivationQ8_1` per distinct float source activation read
/// by any `QuantizedActivation(Q8_1)` equation in `eqns`, deduplicate any duplicate
/// `OpKind::QuantizeActivationQ8_1` equations on the same source, and rewrite every reader to
/// consume the single shared `DType::I32` `Q8_1` value. Returns `true` if `eqns` was modified.
pub(crate) fn quantize_activations_in_edit(
    g: &Graph,
    edit: &mut GraphEdit,
    eqns: &mut Vec<Eqn>,
) -> bool {
    let mut quantized_of: HashMap<ValueId, ValueId> = HashMap::new();
    let mut alias: HashMap<ValueId, ValueId> = HashMap::new();
    let mut out: Vec<Eqn> = Vec::with_capacity(eqns.len());
    let mut changed = false;

    for mut eqn in std::mem::take(eqns) {
        // Rewrite any input referencing a deduplicated QuantizeActivationQ8_1 value.
        if !alias.is_empty() {
            for input in &mut eqn.inputs {
                if let Atom::Value(id) = input
                    && let Some(&canon) = alias.get(id)
                {
                    *id = canon;
                    changed = true;
                }
            }
        }

        if let OpKind::QuantizeActivationQ8_1 = eqn.op
            && let [Atom::Value(src)] = eqn.inputs.as_slice()
        {
            if let Some(&existing) = quantized_of.get(src) {
                alias.insert(eqn.out, existing);
                changed = true;
                continue;
            }
            quantized_of.insert(*src, eqn.out);
            out.push(eqn);
            continue;
        }

        if is_q8_1_reader(&eqn.op)
            && let Some(Atom::Value(act_id)) = eqn.inputs.first().copied()
        {
            let aval = g.aval(act_id);
            if aval.dtype != DType::I32 {
                let q_id = if let Some(&existing) = quantized_of.get(&act_id) {
                    existing
                } else {
                    let mut q_shape = aval.shape.clone();
                    if let Some(last) = q_shape.last_mut() {
                        *last = q8_1_row_words(*last);
                    }
                    let q_val = edit.push_value(ValueMeta::new(
                        TensorType::new(q_shape, DType::I32),
                        Storage::Device,
                        None,
                    ));
                    out.push(Eqn {
                        op: OpKind::QuantizeActivationQ8_1,
                        inputs: vec![Atom::Value(act_id)],
                        out: q_val,
                        layer: eqn.layer,
                    });
                    quantized_of.insert(act_id, q_val);
                    q_val
                };
                eqn.inputs[0] = Atom::Value(q_id);
                changed = true;
            }
        }

        out.push(eqn);
    }

    *eqns = out;
    changed
}

/// Deduplicate `OpKind::QuantizeActivationQ8_1` equations sharing one source activation `ValueId`
/// and rewrite every `QuantizedActivation(Q8_1)` reader (`PackedContraction`,
/// `ContractionEpilogue`, `SiblingContraction`) to consume the single shared `DType::I32` value.
/// Returns `g` unchanged when no equation needs rewriting or deduplication.
pub(crate) fn quantize_activations(g: &Graph) -> Result<Graph, EditError> {
    let has_q8_1 = g
        .eqns()
        .iter()
        .any(|eqn| matches!(eqn.op, OpKind::QuantizeActivationQ8_1) || is_q8_1_reader(&eqn.op));
    if !has_q8_1 {
        return Ok(g.clone());
    }
    let mut edit = g.edit();
    let mut eqns = g.eqns().to_vec();
    if !quantize_activations_in_edit(g, &mut edit, &mut eqns) {
        return Ok(g.clone());
    }
    edit.set_eqns(eqns);
    edit.commit()
}
