//! The two chains of primitives the Intel NPU computes with a native op of its vendor compiler (POOT-1704).
//!
//! The vendor compiler rewrites a computed FP16 divisor by clamping it to `[1e-4, 65504]` (the value under the
//! root for a square-root divisor), so a divide it lowers itself returns a wrong finite value for a negative, zero
//! or small divisor. Its own pass turns an RMS norm into its `RMS` op first, but only while it recognizes the
//! chain. [`form_native_ops`] makes that step poot's: an RMS norm and a SiLU become one composite equation each,
//! which the table lowers to `RMS` and `Swish`, so neither has a divide the compiler can clamp. The composites are
//! [`OpKind::FusedRow`] and [`OpKind::Fused`], whose steps are the primitives they replace, so their definition
//! is the graph's own.

use std::collections::{HashMap, HashSet};

use poot_graph_ir::op::{
    ElementwiseBinOp, ElementwiseUnOp, FusedOp, FusedOperand, FusedRegion, FusedStep, RedOp,
    RowRegion, RowStep,
};
use poot_graph_ir::{Atom, EditError, Eqn, Graph, LocalId, OpKind, Scalar, ValueId};
use poot_tensor::DType;

/// A native op of the vendor compiler a composite equation is lowered to.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum NativeOp {
    /// `RMS`: `x / sqrt(mean(x^2) + epsilon)` over the last axis.
    Rms {
        /// The epsilon under the root.
        epsilon: f32,
    },
    /// `Swish`: `x / (1 + exp(-x))`.
    Swish,
}

/// Whether `epsilon` is one the NPU's `RMS` takes the place of a chain with: a positive value that is finite and
/// nonzero in FP16.
fn admitted_epsilon(epsilon: f32) -> bool {
    let bits = poot_tensor::float::f32_to_f16(epsilon);
    epsilon.is_finite()
        && epsilon > 0.0
        && bits != 0
        && poot_tensor::float::f16_to_f32(bits).is_finite()
}

/// The axis an RMS norm of a value of `shape` runs over for the compiler's `RMS` to take it: the last, at ranks one
/// to four. At rank five the vendor stack of `npu-stack.pin` ends the process with a segmentation fault, on the
/// `RMS` op and on the norm's chain of primitives alike.
fn rms_axis(shape: &[usize]) -> Option<usize> {
    ((1..=4).contains(&shape.len()) && !shape.contains(&0)).then(|| shape.len() - 1)
}

fn local(index: usize) -> FusedOperand {
    FusedOperand::Local(LocalId::new(index))
}

fn literal(value: f32) -> FusedOperand {
    FusedOperand::Lit(Scalar::F32(value))
}

fn binary(op: ElementwiseBinOp, left: FusedOperand, right: FusedOperand) -> RowStep {
    RowStep::Pointwise {
        op: FusedOp::Binary(op),
        inputs: vec![left, right],
    }
}

/// The RMS norm of local `0`, rows of `width` along `axis`: `x / sqrt(sum(x * x) * (1 / width) + epsilon)`, the
/// chain `poot_graph_ir`'s RMS and layer norms trace.
fn rms_region(axis: usize, width: usize, epsilon: f32) -> RowRegion {
    RowRegion {
        n_inputs: 1,
        axis,
        steps: vec![
            binary(ElementwiseBinOp::Mul, local(0), local(0)),
            RowStep::Reduce {
                op: RedOp::Sum,
                input: local(1),
            },
            binary(ElementwiseBinOp::Mul, local(2), literal(1.0 / width as f32)),
            binary(ElementwiseBinOp::Add, local(3), literal(epsilon)),
            RowStep::Pointwise {
                op: FusedOp::Unary(ElementwiseUnOp::Sqrt),
                inputs: vec![local(4)],
            },
            binary(ElementwiseBinOp::Div, local(0), local(5)),
        ],
        output: LocalId::new(6),
        side_outputs: Vec::new(),
    }
}

/// SiLU of local `0`: `x / (exp(-x) + 1)`, the chain `poot_graph_ir`'s `silu` traces.
fn silu_region() -> FusedRegion {
    let step = |op, inputs| FusedStep { op, inputs };
    FusedRegion {
        n_inputs: 1,
        steps: vec![
            step(FusedOp::Unary(ElementwiseUnOp::Neg), vec![local(0)]),
            step(FusedOp::Unary(ElementwiseUnOp::Exp), vec![local(1)]),
            step(
                FusedOp::Binary(ElementwiseBinOp::Add),
                vec![local(2), literal(1.0)],
            ),
            step(
                FusedOp::Binary(ElementwiseBinOp::Div),
                vec![local(0), local(3)],
            ),
        ],
        output: LocalId::new(4),
        pack: Vec::new(),
    }
}

/// The native op that computes `eqn`, when it is one of the composites [`form_native_ops`] builds over an FP16
/// operand.
pub(crate) fn native_op(graph: &Graph, eqn: &Eqn) -> Option<NativeOp> {
    let &[Atom::Value(x)] = eqn.inputs.as_slice() else {
        return None;
    };
    let aval = graph.aval(x);
    if aval.dtype != DType::F16 || graph.aval(eqn.out) != aval {
        return None;
    }
    match &eqn.op {
        OpKind::FusedRow(region) => {
            let axis = rms_axis(&aval.shape)?;
            let Some(RowStep::Pointwise { inputs, .. }) = region.steps.get(3) else {
                return None;
            };
            let Some(&FusedOperand::Lit(Scalar::F32(epsilon))) = inputs.get(1) else {
                return None;
            };
            (admitted_epsilon(epsilon) && *region == rms_region(axis, aval.shape[axis], epsilon))
                .then_some(NativeOp::Rms { epsilon })
        }
        OpKind::Fused(region) => (*region == silu_region()).then_some(NativeOp::Swish),
        _ => None,
    }
}

/// The equations of a graph and how often each value is read: by an equation's operand, once per operand, and
/// once by each output that publishes it.
struct Readers<'g> {
    producers: HashMap<ValueId, &'g Eqn>,
    reads: HashMap<ValueId, usize>,
}

impl<'g> Readers<'g> {
    fn of(graph: &'g Graph) -> Self {
        let producers = graph.eqns().iter().map(|eqn| (eqn.out, eqn)).collect();
        let mut reads: HashMap<ValueId, usize> = HashMap::new();
        let operands = graph
            .eqns()
            .iter()
            .flat_map(|eqn| &eqn.inputs)
            .filter_map(|operand| match operand {
                Atom::Value(id) => Some(*id),
                Atom::Lit(_) => None,
            });
        for id in operands.chain(graph.liveness_roots()) {
            *reads.entry(id).or_default() += 1;
        }
        Readers { producers, reads }
    }

    /// The operands of the equation that defines `id`, when it computes `op` and exactly one reader reads `id`: an
    /// interior value of a chain, which goes with the equation that replaces the chain.
    fn interior(&self, id: ValueId, op: &OpKind) -> Option<&'g [Atom]> {
        let eqn = *self.producers.get(&id)?;
        (self.reads.get(&id) == Some(&1) && eqn.op == *op).then_some(eqn.inputs.as_slice())
    }
}

/// A chain a divide ends: the composite that replaces the divide, and the values the chain defines below it.
struct Chain {
    op: OpKind,
    interior: Vec<ValueId>,
}

/// The RMS norm `eqn` ends, if it is exactly [`rms_region`]'s chain: `x / den` with `den` the square root of
/// `sum(x * x, last axis) * (1 / width) + epsilon`, `x` of rank one to four ([`rms_axis`]), `epsilon` a positive
/// literal finite and nonzero in FP16, and the square, the sum, the product, the addition and the square root each
/// read only by the next step. A chain with a part something else reads is not replaced: its divide stays, and is
/// judged like any other.
fn rms_chain(graph: &Graph, readers: &Readers<'_>, eqn: &Eqn) -> Option<Chain> {
    let &[Atom::Value(x), Atom::Value(den)] = eqn.inputs.as_slice() else {
        return None;
    };
    let aval = graph.aval(x);
    let axis = rms_axis(&aval.shape)?;
    let width = aval.shape[axis];
    if aval.dtype != DType::F16 || graph.aval(eqn.out) != aval {
        return None;
    }
    let add = OpKind::Binary(ElementwiseBinOp::Add);
    let mul = OpKind::Binary(ElementwiseBinOp::Mul);
    let sum = OpKind::Reduce {
        op: RedOp::Sum,
        axis,
        keepdim: true,
    };
    let &[Atom::Value(shifted)] = readers.interior(den, &OpKind::Unary(ElementwiseUnOp::Sqrt))?
    else {
        return None;
    };
    let &[Atom::Value(mean), Atom::Lit(Scalar::F32(epsilon))] = readers.interior(shifted, &add)?
    else {
        return None;
    };
    let &[Atom::Value(total), Atom::Lit(Scalar::F32(scale))] = readers.interior(mean, &mul)? else {
        return None;
    };
    let &[Atom::Value(square)] = readers.interior(total, &sum)? else {
        return None;
    };
    let squares_x = readers.interior(square, &mul)? == [Atom::Value(x), Atom::Value(x)];
    (squares_x && scale.to_bits() == (1.0 / width as f32).to_bits() && admitted_epsilon(epsilon))
        .then(|| Chain {
            op: OpKind::FusedRow(rms_region(axis, width, epsilon)),
            interior: vec![den, shifted, mean, total, square],
        })
}

/// The SiLU `eqn` ends, if it is exactly [`silu_region`]'s chain: `x / (exp(-x) + 1)`, the negation, the
/// exponential and the addition each read only by the next step.
fn silu_chain(graph: &Graph, readers: &Readers<'_>, eqn: &Eqn) -> Option<Chain> {
    let &[Atom::Value(x), Atom::Value(den)] = eqn.inputs.as_slice() else {
        return None;
    };
    let aval = graph.aval(x);
    if aval.dtype != DType::F16 || graph.aval(eqn.out) != aval {
        return None;
    }
    let &[Atom::Value(exponential), Atom::Lit(Scalar::F32(one))] =
        readers.interior(den, &OpKind::Binary(ElementwiseBinOp::Add))?
    else {
        return None;
    };
    let &[Atom::Value(negated)] =
        readers.interior(exponential, &OpKind::Unary(ElementwiseUnOp::Exp))?
    else {
        return None;
    };
    let negates_x =
        readers.interior(negated, &OpKind::Unary(ElementwiseUnOp::Neg))? == [Atom::Value(x)];
    (negates_x && one.to_bits() == 1.0f32.to_bits()).then(|| Chain {
        op: OpKind::Fused(silu_region()),
        interior: vec![den, exponential, negated],
    })
}

/// The graph transform that replaces every divide ending an RMS norm or a SiLU by one composite equation over
/// the norm's or the SiLU's operand, and drops the equations of the chain, which nothing else reads. It runs on
/// the narrowed graph, so the values it matches are the FP16 ones the device computes.
///
/// # Errors
///
/// [`EditError`] when the rewritten graph is not a valid graph.
pub(crate) fn form_native_ops(graph: &Graph) -> Result<Graph, EditError> {
    let readers = Readers::of(graph);
    let chains: HashMap<ValueId, Chain> = graph
        .eqns()
        .iter()
        .filter(|eqn| eqn.op == OpKind::Binary(ElementwiseBinOp::Div))
        .filter_map(|eqn| {
            rms_chain(graph, &readers, eqn)
                .or_else(|| silu_chain(graph, &readers, eqn))
                .map(|chain| (eqn.out, chain))
        })
        .collect();
    if chains.is_empty() {
        return Ok(graph.clone());
    }
    let dropped: HashSet<ValueId> = chains
        .values()
        .flat_map(|chain| chain.interior.iter().copied())
        .collect();
    let mut edit = graph.edit();
    let eqns = graph
        .eqns()
        .iter()
        .filter(|eqn| !dropped.contains(&eqn.out))
        .map(|eqn| match chains.get(&eqn.out) {
            Some(chain) => Eqn {
                op: chain.op.clone(),
                inputs: eqn.inputs[..1].to_vec(),
                out: eqn.out,
                layer: eqn.layer,
            },
            None => eqn.clone(),
        })
        .collect();
    *edit.eqns_mut() = eqns;
    edit.commit()
}

#[cfg(test)]
mod tests;
