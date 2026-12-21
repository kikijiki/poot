//! Op-level numerics classification and the tier-2 class a compiled program publishes (ADR-0101
//! decision 2). A pass's contribution is derived from the graphs it rewrote ([`NumericsDelta`]).
//!
//! These classes describe device scheduling and comparison tolerances. They are not proofs of
//! semantic equivalence: every graph rewrite must separately preserve the CPU computation, including
//! intermediate rounding and every observable output and state value.
//!
//! A graph rewrite is described by the strongest of these over the equations it produced:
//!
//! - [`NumericsProperty::Exact`] preserves every result and carried value bit for bit, so the oracle's
//!   tier-1 equality still holds.
//! - [`NumericsProperty::Unfused`] is the hardware baseline: ordinary float arithmetic a device runs
//!   without a pass rewriting it (an untiled contraction, a reduction, a float elementwise chain). The
//!   CPU oracle is not bit-identical to a real device for it (ADR-0101 Context: the unoptimized wgpu
//!   route differs in every logit, max 2.8e-6), so it is a tier-2 class, never `BitExact`.
//! - [`NumericsProperty::Reassociating`] reorders float arithmetic (fusion, tiling, flash, rope).
//! - [`NumericsProperty::Narrowing`] narrows storage (a dtype retype or a quantized decode), losing
//!   precision the wider computation kept.
//!
//! The properties are ordered by severity, so the strongest one a graph exhibits is a fold. A compiled
//! program publishes [`NumericsProperty::tier2_class`] of that fold, and a device result is compared with
//! the oracle within [`Tier2Class::tolerance`]. [`NumericsDelta`] reads the ops a rewrite produced off the two
//! graphs, so a pass that reassociates cannot publish a tolerance that is too tight.

use std::collections::HashMap;

use super::{Graph, OpKind, ValueId};
use crate::graph::Eqn;
use crate::op::RedOp;
use crate::precision::OperandPrecision;
use crate::types::{DType, DTypeClass, DTypeClassExt};

/// Device scheduling behavior (ADR-0101 decision 2), ordered by severity. This describes comparison
/// tolerances; semantic rewrite legality requires a separate proof.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum NumericsProperty {
    /// The pass adds no device rounding or reassociation. A whole program reaches `BitExact` only
    /// when its baseline and every pass are exact; removing a float identity does not erase the
    /// surrounding program's float baseline.
    Exact,
    /// The unfused hardware baseline: a real device's float contraction, reduction or elementwise
    /// arithmetic, which the CPU oracle does not reproduce bit for bit.
    Unfused,
    /// Float arithmetic is reassociated (fusion, tiling, flash, rope fusion).
    Reassociating,
    /// Storage is narrowed (a dtype retype or a packed/quantized decode).
    Narrowing,
    /// Activations are quantized to integer blocks (e.g. `Q8_1`), where a 1-ulp upstream f32 change can flip
    /// a half-integer RNE tie by one quantization step (`1 / 127`).
    QuantizingActivation,
}

impl NumericsProperty {
    /// The stronger (looser) of two declarations.
    pub fn strongest(self, other: Self) -> Self {
        self.max(other)
    }

    /// The comparison class a program whose strongest property is `self` publishes.
    pub fn tier2_class(self) -> Tier2Class {
        match self {
            NumericsProperty::Exact => Tier2Class::BitExact,
            NumericsProperty::Unfused => Tier2Class::Unfused,
            NumericsProperty::Reassociating => Tier2Class::Reassociating,
            NumericsProperty::Narrowing => Tier2Class::NarrowStorage,
            NumericsProperty::QuantizingActivation => Tier2Class::QuantizedActivation,
        }
    }
}

/// The tier-2 comparison class of a compiled program (ADR-0101 decision 2), derived from the strongest
/// [`NumericsProperty`] its graph exhibits and ordered like it. A device is compared with the oracle
/// within [`Tier2Class::tolerance`]; [`Tier2Class::BitExact`] is the tier-1 bit-for-bit comparison,
/// reachable only for a graph whose float arithmetic a device never executes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Tier2Class {
    /// The graph runs no float arithmetic a device executes: compare every element bit for bit.
    BitExact,
    /// The graph runs ordinary unfused float arithmetic: compare within the hardware baseline
    /// tolerance.
    Unfused,
    /// A pass reassociated float arithmetic: compare within the reassociating tolerance.
    Reassociating,
    /// A pass narrowed storage: compare within the wider narrow-storage tolerance.
    NarrowStorage,
    /// A pass quantized activations into integer blocks (`Q8_1`): compare within the quantized-activation
    /// tolerance (`1.5e-2`), strictly looser than `NarrowStorage` without loosening `NarrowStorage`.
    QuantizedActivation,
}

impl Tier2Class {
    /// The one published table from a class to its comparison tolerance, relative to
    /// `max(|oracle element|, 1)`: a device element agrees when `|device - oracle| <= tolerance *
    /// max(|oracle element|, 1)`. Each class is looser than the one before it, because a pass of that
    /// class does more to the arithmetic. Every parity comparison reads this table; no row picks its own.
    pub const fn tolerance(self) -> f32 {
        match self {
            Tier2Class::BitExact => 0.0,
            Tier2Class::Unfused => 1e-4,
            Tier2Class::Reassociating => 1e-3,
            Tier2Class::NarrowStorage => 5e-3,
            Tier2Class::QuantizedActivation => 1.5e-2,
        }
    }
}

/// The property a single op implies, independent of any pass declaration. `out_dtype` decides whether
/// an elementwise op is float arithmetic (a real-device tier-2 class) or an exact-integer op (tier 1).
fn implied_op_numerics(op: &OpKind, out_dtype: DType) -> NumericsProperty {
    // An op that declares its operand precision is classed by it, whatever the op itself implies: a narrowed
    // operand moves a result by a narrow ulp when an upstream f32 ulp flips its rounding (`Tier2Class::NarrowStorage`),
    // and quantized activations can flip by one int8 step on an RNE tie (`Tier2Class::QuantizedActivation`).
    match op.operand_precision() {
        Some(OperandPrecision::QuantizedActivation(_)) => {
            return NumericsProperty::QuantizingActivation;
        }
        Some(OperandPrecision::Narrow(_)) => return NumericsProperty::Narrowing,
        Some(OperandPrecision::Exact) | None => {}
    }
    op_baseline_numerics(op, out_dtype)
}

/// The property an op implies at its declared precision.
fn op_baseline_numerics(op: &OpKind, out_dtype: DType) -> NumericsProperty {
    match op {
        OpKind::Fused(_)
        | OpKind::FusedRow(_)
        | OpKind::ContractionEpilogue {
            prologue: Some(_), ..
        }
        | OpKind::Attention(_)
        | OpKind::Rope { .. }
        | OpKind::Scan(_)
        | OpKind::SelectedAttention(_) => NumericsProperty::Reassociating,
        // Cross-replica `AllReduce(Sum)` combines partial sums across ranks in rank order, reassociating
        // float summation relative to a single-device contraction (matches `ShardedGraph::numerics`).
        // `AllReduce(Max)` is a cross-replica reduction on the unfused hardware baseline.
        OpKind::AllReduce { op: RedOp::Sum, .. } => NumericsProperty::Reassociating,
        OpKind::AllReduce { op: RedOp::Max, .. } => NumericsProperty::Unfused,
        OpKind::QuantizeActivationQ8_1 => NumericsProperty::QuantizingActivation,
        OpKind::PackedDequant { .. }
        | OpKind::PackedContraction { .. }
        | OpKind::PackedRowGather { .. }
        | OpKind::DenseContraction { .. }
        | OpKind::GroupedDenseContraction { .. }
        | OpKind::SiblingContraction { .. }
        | OpKind::DenseRowGather { .. }
        | OpKind::IndexedMatMul { .. } => NumericsProperty::Narrowing,
        OpKind::Cast { to }
            if matches!(to.class(), DTypeClass::StorageOnly | DTypeClass::Packed)
                || *to == DType::F16
                || *to == DType::BF16 =>
        {
            NumericsProperty::Narrowing
        }
        OpKind::Cast { .. } => NumericsProperty::Exact,
        // The unfused hardware baseline. A contraction, reduction, or token sampler operates over device
        // floats in a device-defined order, and a float elementwise chain is another device-executed
        // arithmetic path, so none of them is bit-exact against the CPU oracle.
        OpKind::MatMul { .. }
        | OpKind::ContractionEpilogue { prologue: None, .. }
        | OpKind::Reduce { .. }
        | OpKind::SampleToken { .. } => NumericsProperty::Unfused,
        OpKind::Binary(_) | OpKind::Unary(_)
            if matches!(out_dtype.class(), DTypeClass::Arithmetic) =>
        {
            NumericsProperty::Unfused
        }
        // `Select` is a select, not arithmetic: it moves a branch's bits, so it stays exact at any dtype.
        // Movement, I32/quantized elementwise, exact integer index ops, and exact counter-based uniform
        // noise preserve their operand bits: the exact-integer and exact-I32 paths are the only ones
        // that stay bit-exact on a device.
        OpKind::Binary(_)
        | OpKind::Unary(_)
        | OpKind::Select
        | OpKind::Broadcast { .. }
        | OpKind::Reshape { .. }
        | OpKind::Transpose { .. }
        | OpKind::Slice { .. }
        | OpKind::Concat { .. }
        | OpKind::Iota { .. }
        | OpKind::Gather { .. }
        | OpKind::ScatterUpdate
        | OpKind::ArgTopK { .. }
        | OpKind::ExpertGroup { .. }
        | OpKind::DynamicUpdateSlice { .. }
        | OpKind::SideOutput { .. }
        | OpKind::BlockTopK(_)
        | OpKind::StableRank(_)
        | OpKind::AllGather { .. }
        | OpKind::RandomUniform { .. } => NumericsProperty::Exact,
    }
}

/// The strongest property the equations of `g` exhibit, read off their ops and output dtypes. This is
/// the ground truth a program publishes and a declaration is checked against, never a restatement of a
/// declaration.
pub fn implied_numerics(g: &Graph) -> NumericsProperty {
    g.eqns()
        .iter()
        .map(|eqn| implied_op_numerics(&eqn.op, g.aval(eqn.out).dtype))
        .fold(NumericsProperty::Exact, NumericsProperty::strongest)
}

/// An arithmetic rewrite withheld because the graph supplies no exact numerical proof.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NumericalRewriteReason {
    /// Moving a scale across a contraction can change overflow, underflow and rounding.
    ScalarAcrossContraction,
    /// Multiplication by a rounded reciprocal is not division.
    ReciprocalRounding,
}

/// A retained primitive candidate and the numerical condition preventing its rewrite.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NumericalRewriteDecline {
    /// The value the declined rewrite would have produced.
    pub value: ValueId,
    /// The numerical condition that makes the rewrite unsound.
    pub reason: NumericalRewriteReason,
}

/// Why a pass's declaration is too weak for the graph it produced.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum NumericsError {
    /// The pass declared a property weaker than its output exhibits.
    #[error(
        "pass {pass:?} declares {declared:?} but produced ops that imply {implied:?}, so the program's \
         tier-2 tolerance would be too tight"
    )]
    UnderDeclared {
        /// The pass whose declaration is too weak.
        pass: &'static str,
        /// The property the pass declared.
        declared: NumericsProperty,
        /// The strongest property the produced ops exhibit.
        implied: NumericsProperty,
    },
}

/// What a rewrite did to a graph's device arithmetic, read off the two graphs and nothing else: the strongest
/// property among the equations it produced. An equation is produced when its output is new or its op or output
/// type changed. A pass declares nothing: the program's class absorbs what it produced, so a pass that
/// introduces a reassociating op cannot publish a tolerance that is too tight.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NumericsDelta {
    /// The strongest property among the equations the rewrite added or changed.
    pub produced: NumericsProperty,
}

impl NumericsDelta {
    /// The delta of rewriting `before` into `after`.
    pub fn between(before: &Graph, after: &Graph) -> Self {
        let before_at: HashMap<ValueId, &Eqn> = before.eqns().iter().map(|e| (e.out, e)).collect();
        let class = |g: &Graph, eqn: &Eqn| implied_op_numerics(&eqn.op, g.aval(eqn.out).dtype);
        let same = |old: &Eqn, new: &Eqn| {
            old.op == new.op && before.aval(old.out).dtype == after.aval(new.out).dtype
        };
        let produced = after
            .eqns()
            .iter()
            .filter(|new| before_at.get(&new.out).is_none_or(|old| !same(old, new)))
            .map(|eqn| class(after, eqn))
            .fold(NumericsProperty::Exact, NumericsProperty::strongest);
        Self { produced }
    }
}

#[cfg(test)]
mod operand_precision_tests {
    use super::*;
    use crate::builder::Builder;
    use crate::op::ContractionHead;
    use crate::precision::{FragmentDtype, OperandPrecision};
    use crate::types::TensorType;

    const BF16: OperandPrecision = OperandPrecision::Narrow(FragmentDtype::Bf16);

    /// A graph of one f32 matmul read as `precision`.
    fn matmul(precision: OperandPrecision) -> Graph {
        let b = Builder::for_tests();
        let x = b.constant("x", TensorType::f32(vec![4, 8])).unwrap();
        let w = b.constant("w", TensorType::f32(vec![8, 3])).unwrap();
        let out = b.matmul_as(x, w, precision).unwrap();
        b.finish(out).unwrap()
    }

    /// The class a program publishes follows from the precision its ops declare and nothing else: an exact matmul
    /// is the unfused hardware baseline, a narrowed one is the narrow-storage class (a 1-ulp f32 difference upstream
    /// flips one narrow rounding and moves an element by a narrow ulp). Mutation: map `Narrow` to `Reassociating`
    /// in `implied_op_numerics`; the program publishes the tighter 1e-3 tolerance and the narrow row goes red.
    #[test]
    fn the_published_class_follows_the_declared_precision() {
        let class = |precision| implied_numerics(&matmul(precision)).tier2_class();
        assert_eq!(class(OperandPrecision::Exact), Tier2Class::Unfused);
        assert_eq!(class(BF16), Tier2Class::NarrowStorage);
    }

    /// A dump names the precision only when the op narrows, so an exact program prints as it always did; the
    /// parameter hash tells the precisions apart.
    #[test]
    fn a_dump_and_a_hash_tell_the_precisions_apart() {
        use std::hash::{DefaultHasher, Hasher};
        let ops = [
            OpKind::matmul(),
            OpKind::matmul().with_operand_precision(BF16),
        ];
        assert_eq!(ops[0].name(), "matmul");
        assert_eq!(ops[1].name(), "matmul precision=narrow(bf16)");
        let hashed = |op: &OpKind| {
            let mut h = DefaultHasher::new();
            std::hash::Hash::hash(op, &mut h);
            h.finish()
        };
        assert_ne!(hashed(&ops[0]), hashed(&ops[1]));
    }

    /// An op and its epilogue head agree on the precision, and every op without one reports none.
    #[test]
    fn a_head_carries_the_precision_of_its_op() {
        for precision in [OperandPrecision::Exact, BF16] {
            let heads = [
                ContractionHead::MatMul { precision },
                ContractionHead::Dense {
                    weight: DType::BF16,
                    precision,
                },
                ContractionHead::Indexed {
                    rows: crate::op::ExpertRows::PerRow,
                    precision,
                },
            ];
            for head in heads {
                assert_eq!(head.op().operand_precision(), Some(precision));
                assert_eq!(
                    head.with_precision(OperandPrecision::Exact).precision(),
                    OperandPrecision::Exact
                );
            }
        }
        assert_eq!(OpKind::Select.operand_precision(), None);
        assert_eq!(OpKind::Select.with_operand_precision(BF16), OpKind::Select);
    }

    /// POOT-1749 (P2-13): `op_baseline_numerics` exhaustively matches `OpKind` and reports
    /// `AllReduce` and `SampleToken` as non-exact (`AllReduce(Sum)` as `Reassociating`,
    /// `AllReduce(Max)` and every `SampleToken` rule as `Unfused`), while preserving `Exact` for
    /// pure movement/collective-gather/exact-noise ops.
    ///
    /// Mutation: classify `AllReduce` or `SampleToken` as `NumericsProperty::Exact`; the
    /// assertions below go red.
    #[test]
    fn all_reduce_and_sample_token_are_classified_non_exact() {
        use crate::op::{RedOp, SampleRule};

        assert_eq!(
            op_baseline_numerics(
                &OpKind::AllReduce {
                    op: RedOp::Sum,
                    axis: 0,
                },
                DType::F32,
            ),
            NumericsProperty::Reassociating
        );
        assert_eq!(
            op_baseline_numerics(
                &OpKind::AllReduce {
                    op: RedOp::Max,
                    axis: 0,
                },
                DType::F32,
            ),
            NumericsProperty::Unfused
        );
        for rule in [
            SampleRule::Greedy,
            SampleRule::Gumbel,
            SampleRule::GumbelTopK,
            SampleRule::GumbelTopKTopP,
        ] {
            let prop = op_baseline_numerics(&OpKind::SampleToken { rule }, DType::I32);
            assert_ne!(
                prop,
                NumericsProperty::Exact,
                "SampleToken({rule:?}) must not be Exact"
            );
            assert_eq!(prop, NumericsProperty::Unfused);
        }
        assert_eq!(
            op_baseline_numerics(
                &OpKind::AllGather {
                    axis: 1,
                    world: std::num::NonZeroU32::new(2).unwrap(),
                },
                DType::F32,
            ),
            NumericsProperty::Exact
        );
        assert_eq!(
            op_baseline_numerics(&OpKind::RandomUniform { cols: 8 }, DType::F32),
            NumericsProperty::Exact
        );

        // Also check through `implied_numerics` on real graphs.
        let b = Builder::for_tests();
        let x = b.constant("x", TensorType::f32(vec![2, 4])).unwrap();
        let reduced = b.all_reduce(x, RedOp::Sum, 1).unwrap();
        let reduced_graph = b.finish(reduced).unwrap();
        assert_eq!(
            implied_numerics(&reduced_graph),
            NumericsProperty::Reassociating
        );

        let b = Builder::for_tests();
        let logits = b.constant("logits", TensorType::f32(vec![1, 8])).unwrap();
        let sampled = b
            .sample_token(SampleRule::Greedy, logits, None, None, None)
            .unwrap();
        let sampled_graph = b.finish(sampled).unwrap();
        assert_eq!(implied_numerics(&sampled_graph), NumericsProperty::Unfused);
    }

    /// FR-008: `QuantizingActivation` / `Tier2Class::QuantizedActivation` (`1.5e-2`) orders strictly
    /// looser than `NarrowStorage` (`5e-3`), leaves all existing classes unchanged, and classifies
    /// graphs containing `QuantizeActivationQ8_1` or `OperandPrecision::QuantizedActivation(Q8_1)`.
    #[test]
    fn quantized_activation_numerics_and_tier2_ordering() {
        use crate::precision::{ActivationQuant, q8_1_row_words};
        use poot_quant::{PackedWeight, WeightFormat};

        assert!(Tier2Class::BitExact < Tier2Class::Unfused);
        assert!(Tier2Class::Unfused < Tier2Class::Reassociating);
        assert!(Tier2Class::Reassociating < Tier2Class::NarrowStorage);
        assert!(Tier2Class::NarrowStorage < Tier2Class::QuantizedActivation);

        assert_eq!(Tier2Class::BitExact.tolerance(), 0.0);
        assert_eq!(Tier2Class::Unfused.tolerance(), 1e-4);
        assert_eq!(Tier2Class::Reassociating.tolerance(), 1e-3);
        assert_eq!(Tier2Class::NarrowStorage.tolerance(), 5e-3);
        assert_eq!(Tier2Class::QuantizedActivation.tolerance(), 1.5e-2);
        assert!(
            Tier2Class::QuantizedActivation.tolerance() > Tier2Class::NarrowStorage.tolerance()
        );
        assert_eq!(
            NumericsProperty::QuantizingActivation.tier2_class(),
            Tier2Class::QuantizedActivation
        );

        let q8 = OperandPrecision::QuantizedActivation(ActivationQuant::Q8_1);
        assert_eq!(q8.fragment_dtype(), None);
        assert_eq!(q8.stored_activation(), None);
        assert_eq!(q8.to_string(), "quantized_activation(q8_1)");
        assert_eq!(q8_1_row_words(32), 12);
        assert_eq!(q8_1_row_words(64), 20);
        assert_eq!(q8_1_row_words(256), 80);

        let b = Builder::for_tests();
        let x = b.constant("x", TensorType::f32(vec![2, 32])).unwrap();
        let mut plan = b.append_plan(0).unwrap();
        let qx = plan
            .equation(
                OpKind::QuantizeActivationQ8_1,
                vec![crate::Atom::Value(x.id())],
            )
            .unwrap();
        plan.declare_result(qx).unwrap();
        let mut prepared = b.preflight_append(plan).unwrap();
        let out = b.commit_append(&mut prepared).unwrap();
        let q_graph = b.finish(out).unwrap();
        assert_eq!(
            implied_numerics(&q_graph),
            NumericsProperty::QuantizingActivation
        );
        assert_eq!(
            implied_numerics(&q_graph).tier2_class(),
            Tier2Class::QuantizedActivation
        );

        let desc = PackedWeight::try_new(WeightFormat::Q4_0, [4, 32]).unwrap();
        assert_eq!(
            implied_op_numerics(
                &OpKind::PackedContraction {
                    descriptor: desc,
                    rows: crate::op::ContractionRows::Blocks(1),
                    precision: q8,
                },
                DType::F32
            ),
            NumericsProperty::QuantizingActivation
        );
    }
}
