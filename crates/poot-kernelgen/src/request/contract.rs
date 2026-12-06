//! The numerical contract and the AIE row ops.

use super::{BinOp, FusedScalarOp, MathOp, UnOp};

/// How far an AIE op's F32 result may be from the exact (infinitely precise) result, for finite operands
/// whose result is a finite normal number (overflow, underflow and subnormal results are not promised).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ErrorBound {
    /// The IEEE-754 round-to-nearest-even result, bit for bit.
    Exact,
    /// At most `n * f32::EPSILON * max(|a|, |b|)`. The AIE2p adder does not round to nearest even: its
    /// result is faithful (within one unit in the last place of the result, which is up to two units of the
    /// larger operand), and a cancellation that leaves a small result is exact (Sterbenz). The error is
    /// therefore a bound on the operands, not on the result.
    OperandUlps(u32),
    /// At most `n * f32::EPSILON * sum(|term|)` over the terms a running sum adds. Each addition is faithful
    /// to within two units of its larger operand, and no partial sum or term exceeds the sum of the
    /// magnitudes, so `n` additions err by at most `2 * n` such units; the error is a bound on the
    /// magnitudes, not on the result, because a sum that cancels has no relative bound.
    TermsUlps(u32),
    /// [`ErrorBound::TermsUlps`] for a unit that also flushes a result below `f32::MIN_POSITIVE` to zero: at
    /// most `ulps * f32::EPSILON * sum(|term|) + flushes * f32::MIN_POSITIVE`.
    FlushedTermsUlps {
        /// The multiple of `f32::EPSILON` of the sum of the term magnitudes.
        ulps: u32,
        /// The most results the sum may flush.
        flushes: u32,
    },
    /// [`ErrorBound::FlushedTermsUlps`] followed by one round-to-nearest-even narrowing to `BF16` on store:
    /// `|got - oracle| <= ulps * f32::EPSILON * sum(|term|) + flushes * f32::MIN_POSITIVE + bf16_ulp(|oracle|)`,
    /// covering a faithful `f32` sum and the oracle's `f32` sum landing on opposite sides of a `BF16` tie.
    FlushedTermsUlpsBf16 {
        /// The multiple of `f32::EPSILON` of the sum of the term magnitudes.
        ulps: u32,
        /// The most results the sum may flush.
        flushes: u32,
    },
    /// `|got - exact| <= abs + rel * |exact|`.
    Result {
        /// The absolute part of the bound.
        abs: f32,
        /// The relative part of the bound.
        rel: f32,
    },
}

/// The numerical contract of one AIE pointwise op: what its F32 result is promised to be. The AIE2p core has
/// no hardware transcendental unit, so an op is either one the core executes (and rounds in its own way) or
/// a software sequence, and the sequence's accuracy is part of the kernel's identity, not an accident of its
/// lowering. Tier 2 compares a run against the exact result within `bound`, over the inputs in `domain`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NumericalContract {
    /// The contract's name, stated in the kernel's identity.
    pub id: &'static str,
    /// The error the result may have.
    pub bound: ErrorBound,
    /// The inclusive range of the (first) operand the bound is promised over; the core's software sequences
    /// clamp or lose accuracy outside it. An arithmetic contract states every finite value here. A range of operands
    /// cannot state every condition: the matrix unit's contraction also requires the oracle's products and partial
    /// sums to be finite ([`fragment_contraction_contract`](crate::fragment_contraction_contract)).
    pub domain: (f32, f32),
}

/// A contract is part of a kernel's identity, so its `f32` fields hash by bit pattern.
impl std::hash::Hash for ErrorBound {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        std::mem::discriminant(self).hash(state);
        match self {
            Self::Exact => {}
            Self::OperandUlps(n) | Self::TermsUlps(n) => n.hash(state),
            Self::FlushedTermsUlps { ulps, flushes }
            | Self::FlushedTermsUlpsBf16 { ulps, flushes } => {
                ulps.hash(state);
                flushes.hash(state);
            }
            Self::Result { abs, rel } => {
                abs.to_bits().hash(state);
                rel.to_bits().hash(state);
            }
        }
    }
}

impl std::hash::Hash for NumericalContract {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.id.hash(state);
        self.bound.hash(state);
        self.domain.0.to_bits().hash(state);
        self.domain.1.to_bits().hash(state);
    }
}

/// A pointwise op an AIE core runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AieOp {
    /// `a <op> b` over F32.
    Binary(BinOp),
    /// `<op>(x)` over F32: a unary [`FusedScalarOp`] (`Unary`, `Math`, `Recip`, `Tanh` or `Erf`).
    Unary(FusedScalarOp),
}

/// The relative error of the core's software square root over positive normal numbers
/// (`poot-codegen`'s `emit_sqrt_software`: a bit-halving estimate and four Newton steps), measured on an
/// XDNA2 core with margin over the worst error seen.
pub(crate) const SQRT_REL: f32 = 4e-7;

impl AieOp {
    /// The numerical contract the op runs under, or `None` when no lowering is proved for it. An op without a
    /// contract is a typed refusal: it never silently runs under another op's. Each contract was measured on
    /// an XDNA2 core against the exact result (`poot-npu/tests/aie_pointwise.rs`), and the bound has margin
    /// over the worst error seen; an op the real Peano toolchain cannot compile (`sqrt`, `round`, `max`: it
    /// aborts) has none.
    pub fn contract(self) -> Option<NumericalContract> {
        const FINITE: (f32, f32) = (f32::MIN, f32::MAX);
        let exact = |id| NumericalContract {
            id,
            bound: ErrorBound::Exact,
            domain: FINITE,
        };
        let software = |id, domain| NumericalContract {
            id,
            bound: ErrorBound::Result {
                abs: 2e-6,
                rel: 1e-5,
            },
            domain,
        };
        Some(match self {
            AieOp::Binary(BinOp::Add | BinOp::Sub) => NumericalContract {
                id: "f32-add-sub-aie2p-v1",
                bound: ErrorBound::OperandUlps(2),
                domain: FINITE,
            },
            AieOp::Binary(BinOp::Mul) => exact("f32-mul-rne-v1"),
            AieOp::Binary(BinOp::Div) => exact("f32-div-rne-v1"),
            AieOp::Binary(BinOp::Ge) => exact("f32-ge-v1"),
            // A compare and select (the core aborts Peano's `llvm.maxnum`), so the result is one of the
            // operands, exactly. NaN operands are outside the contract.
            AieOp::Binary(BinOp::Max) => exact("f32-max-select-v1"),
            AieOp::Unary(FusedScalarOp::Unary(UnOp::Neg)) => exact("f32-neg-v1"),
            AieOp::Unary(FusedScalarOp::Recip) => exact("f32-recip-rne-v1"),
            // The software sequences (`poot-codegen`'s AIE core lowering): exp clamps its argument to
            // [-88, 88], log is the atanh series, tanh and erf are the devices' shared closed forms.
            AieOp::Unary(FusedScalarOp::Math(MathOp::Exp)) => {
                software("f32-exp-software-v1", (-87.0, 88.0))
            }
            AieOp::Unary(FusedScalarOp::Math(MathOp::Log)) => {
                software("f32-log-software-v1", (f32::MIN_POSITIVE, f32::MAX))
            }
            AieOp::Unary(FusedScalarOp::Math(MathOp::Sqrt)) => NumericalContract {
                id: "f32-sqrt-software-v1",
                bound: ErrorBound::Result {
                    abs: 0.0,
                    rel: SQRT_REL,
                },
                domain: (f32::MIN_POSITIVE, f32::MAX),
            },
            AieOp::Unary(FusedScalarOp::Tanh) => software("f32-tanh-software-v1", FINITE),
            AieOp::Unary(FusedScalarOp::Erf) => software("f32-erf-software-v1", FINITE),
            AieOp::Binary(_) | AieOp::Unary(_) => return None,
        })
    }
}

/// The entry symbol of a serialized body (the AIE core object's C symbol).
pub(super) const AIE_ENTRY: &str = "poot_aie_kernel";
