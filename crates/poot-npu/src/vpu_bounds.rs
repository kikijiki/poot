//! Which divisors the Intel NPU's divide is admitted for (POOT-1704, POOT-1716), and the value ranges that are
//! proved from.
//!
//! The NPU's bare divide is correct only over part of FP16, and outside it returns wrong finite values no range
//! check of a result can see: the vendor compiler clamps a computed FP16 divisor to `[1e-4, 65504]` (the value under
//! the root when the divisor is a square root), so a negative, zero or smaller divisor gives `1e4` times the
//! numerator, and a divisor past `2^14` can give zero (its FP16 reciprocal flushes below `2^-14`). So the lowering
//! admits a computed divisor only where the graph proves it inside `[2^-13, 65504]` or `[-65504, -2^-13]`:
//!
//! - a divisor proven inside `[2^-13, 2^14]` (or a square-root divisor whose radicand is proven inside
//!   `[2^-13, 65504]`) lowers to bare [`VpuOp::Divide`], preserving vendor fusion such as attention softmax;
//! - a divisor proven inside `[2^-13, 65504]` whose upper bound exceeds `2^14`, or inside `[-65504, -2^-13]`,
//!   lowers to [`VpuOp::ScaledDivide`], which rescales both operands by `+-0.125` where `|d| > 8192` and `+-1.0`
//!   otherwise so the hardware `Divide` always sees a positive divisor in `[2^-13, 8188]`.
//!
//! The proof is one forward pass of interval arithmetic over the primitives that matter for it, from literals and
//! the narrowing contract's range for the inputs the device checks. Anything else is unbounded, and unbounded is
//! refused. A finite literal divisor whose FP16 reciprocal is also finite needs no clamp (the compiler folds it into
//! a product) and is admitted whatever its sign.
//!
//! Each FP16 step rounds finite bounds outward to representable binary16 values, flushes subnormal floors toward
//! zero since the device flushes subnormals, and widens any end past `+-65504` to cover both IEEE overflow and the
//! device's saturation to `+-65504`. An equation that may yield NaN (`0 * inf`, `inf - inf`, `sqrt` of a negative
//! value) leaves no bound, so later clamps cannot turn it into a proven range; only `x - max(x, axis)` assumes its
//! lane has a finite maximum (a lane whose every score is `-inf` is outside the proof).

use crate::VpuOp;
use poot_graph_ir::op::{ElementwiseBinOp, ElementwiseUnOp, RedOp};
use poot_graph_ir::{Atom, Eqn, Graph, OpKind, Scalar, ValueId, ValueTable};
use poot_graph_plan::Capability;
use poot_target::VpuCaps;
use poot_tensor::DType;
use poot_tensor::float::{f16_to_f32, f32_to_f16};

/// A computed divisor's magnitude is proven at least `2^DIVISOR_FLOOR_LOG2`: the vendor compiler clamps a computed
/// FP16 divisor to at least `1e-4`.
const DIVISOR_FLOOR_LOG2: i32 = -13;

/// Up to `2^DIVISOR_DIRECT_CEILING_LOG2` (`16384`), a positive computed divisor lowers directly to bare
/// [`VpuOp::Divide`] without operand rescaling.
const DIVISOR_DIRECT_CEILING_LOG2: i32 = 14;

/// A computed divisor's magnitude is proven at most this, FP16's largest finite value: past it the value may
/// overflow FP16 and saturate to `+-65504` on hardware.
const DIVISOR_CEILING: u32 = 65_504;

/// The value under a divisor's square root is proven at least `2^RADICAND_FLOOR_LOG2`: the vendor compiler clamps
/// it to at least `1e-4`, and the device's root of a subnormal is zero.
const RADICAND_FLOOR_LOG2: i32 = -13;

/// The value under a divisor's square root is proven at most this, FP16's largest finite value, where the vendor
/// compiler clamps it.
const RADICAND_CEILING: u32 = 65_504;

/// FP16's largest finite magnitude.
const MAX_FINITE: f64 = 65_504.0;

/// FP16's smallest normal magnitude.
const SMALLEST_NORMAL: f64 = 1.0 / 16_384.0;

/// Greatest finite FP16 value at or below `x`, for finite `x` in `[-MAX_FINITE, MAX_FINITE]`.
fn f16_floor(x: f64) -> f64 {
    let bits = f32_to_f16(x as f32);
    let candidate = f64::from(f16_to_f32(bits));
    let stepped = if candidate <= x {
        bits
    } else if bits == 0x0000 || bits == 0x8000 {
        0x8001
    } else if bits & 0x8000 == 0 {
        bits - 1
    } else {
        bits + 1
    };
    let out = f64::from(f16_to_f32(stepped));
    if out == 0.0 { 0.0 } else { out }
}

/// Least finite FP16 value at or above `x`, for finite `x` in `[-MAX_FINITE, MAX_FINITE]`.
fn f16_ceil(x: f64) -> f64 {
    let out = -f16_floor(-x);
    if out == 0.0 { 0.0 } else { out }
}

/// What the pass proves of a value: no element is NaN, every element is in `[lo, hi]` (`lo <= hi`), and, with
/// `lanes`, every lane along an axis holds an element at or above a floor.
#[derive(Clone, Copy, Debug)]
struct Bounds {
    lo: f64,
    hi: f64,
    lanes: Option<Lanes>,
}

/// Every lane along `axis` holds an element at or above `floor`: what `x - max(x, axis)` and its exponential keep,
/// and what makes a softmax's sum at least one.
#[derive(Clone, Copy, Debug)]
struct Lanes {
    axis: usize,
    floor: f64,
}

impl Bounds {
    /// `[lo, hi]` when both ends are numbers (extended reals) with `lo <= hi`.
    fn new(lo: f64, hi: f64) -> Option<Bounds> {
        (lo <= hi).then_some(Bounds {
            lo,
            hi,
            lanes: None,
        })
    }

    /// The bounds of the elements of both.
    fn union(self, other: Bounds) -> Option<Bounds> {
        Bounds::new(self.lo.min(other.lo), self.hi.max(other.hi))
    }

    /// These bounds for a value of `dtype`: in FP16 an end past `+-65504` widens to cover both IEEE overflow and
    /// the device's saturation to `+-65504`, a finite end rounds outward to binary16, and a subnormal bound that
    /// could flush toward zero is taken as zero.
    fn flushed(mut self, dtype: DType) -> Bounds {
        if dtype != DType::F16 {
            return self;
        }
        if self.hi > MAX_FINITE {
            self.lo = self.lo.min(MAX_FINITE);
            self.hi = f64::INFINITY;
        }
        if self.lo < -MAX_FINITE {
            self.hi = self.hi.max(-MAX_FINITE);
            self.lo = f64::NEG_INFINITY;
        }
        if self.lo.is_finite() {
            self.lo = f16_floor(self.lo);
            if self.lo > 0.0 && self.lo < SMALLEST_NORMAL {
                self.lo = 0.0;
            }
        }
        if self.hi.is_finite() {
            self.hi = f16_ceil(self.hi);
            if self.hi < 0.0 && self.hi > -SMALLEST_NORMAL {
                self.hi = 0.0;
            }
        }
        if let Some(lanes) = &mut self.lanes {
            if lanes.floor > MAX_FINITE {
                lanes.floor = MAX_FINITE;
            } else if lanes.floor < -MAX_FINITE {
                lanes.floor = f64::NEG_INFINITY;
            } else {
                lanes.floor = f16_floor(lanes.floor);
                if lanes.floor > 0.0 && lanes.floor < SMALLEST_NORMAL {
                    lanes.floor = 0.0;
                }
            }
        }
        self
    }
}

/// An inline literal as the value an equation computing in `dtype` reads it as.
fn literal(scalar: Scalar, dtype: DType) -> f64 {
    let value = match scalar {
        Scalar::F32(value) => value,
        Scalar::I32(value) => value as f32,
    };
    match dtype {
        DType::F16 => f64::from(f16_to_f32(f32_to_f16(value))),
        _ => f64::from(value),
    }
}

/// Whether a literal divisor in `dtype` is finite and, in FP16, has a finite FP16 reciprocal so folding `x / d`
/// into `x * (1 / d)` stays inside FP16's finite range.
fn admitted_literal_divisor(scalar: Scalar, dtype: DType) -> bool {
    let value = literal(scalar, dtype);
    match dtype {
        DType::F16 => value.is_finite() && value.abs() * MAX_FINITE >= 1.0,
        _ => value.is_finite() && value != 0.0,
    }
}

/// `a * b`, collapsing `0 * x` to zero only when `x` is finite so `0 * inf` yields `NaN`.
fn product(a: f64, b: f64) -> f64 {
    if (a == 0.0 && b.is_finite()) || (b == 0.0 && a.is_finite()) {
        0.0
    } else {
        a * b
    }
}

/// What one equation proves of its result from what is known of its operands.
fn transfer(
    graph: &Graph,
    caps: &VpuCaps,
    producers: &ValueTable<Option<usize>>,
    known: &ValueTable<Option<Bounds>>,
    eqn: &Eqn,
) -> Option<Bounds> {
    let dtype = graph.aval(eqn.out).dtype;
    let at = |index: usize| match eqn.inputs.get(index) {
        Some(Atom::Value(id)) => known[*id],
        Some(Atom::Lit(scalar)) => {
            let value = literal(*scalar, dtype);
            Bounds::new(value, value).map(|bounds| bounds.flushed(dtype))
        }
        None => None,
    };
    let source = |index: usize| match eqn.inputs.get(index) {
        Some(Atom::Value(id)) => Some(*id),
        _ => None,
    };
    let bounds = match &eqn.op {
        OpKind::Binary(ElementwiseBinOp::Add) => {
            let (a, b) = (at(0)?, at(1)?);
            if (a.hi == f64::INFINITY && b.lo == f64::NEG_INFINITY)
                || (a.lo == f64::NEG_INFINITY && b.hi == f64::INFINITY)
            {
                None
            } else {
                Bounds::new(a.lo + b.lo, a.hi + b.hi)
            }
        }
        OpKind::Binary(ElementwiseBinOp::Sub) => {
            // `x - max(x, axis)` is at most zero and, in every lane along the axis, zero somewhere: the element
            // that is the maximum.
            let from_its_maximum = match (source(0), source(1).and_then(|id| producers[id])) {
                (Some(x), Some(index)) => {
                    let maximum = &graph.eqns()[index];
                    match maximum.op {
                        OpKind::Reduce {
                            op: RedOp::Max,
                            axis,
                            keepdim: true,
                        } if maximum.inputs.first() == Some(&Atom::Value(x)) => Some(axis),
                        _ => None,
                    }
                }
                _ => None,
            };
            match from_its_maximum {
                Some(axis) => Some(Bounds {
                    lo: f64::NEG_INFINITY,
                    hi: 0.0,
                    lanes: Some(Lanes { axis, floor: 0.0 }),
                }),
                None => {
                    let (a, b) = (at(0)?, at(1)?);
                    if (a.hi == f64::INFINITY && b.hi == f64::INFINITY)
                        || (a.lo == f64::NEG_INFINITY && b.lo == f64::NEG_INFINITY)
                    {
                        None
                    } else {
                        Bounds::new(a.lo - b.hi, a.hi - b.lo)
                    }
                }
            }
        }
        OpKind::Binary(ElementwiseBinOp::Mul) => {
            let (a, b) = (at(0)?, at(1)?);
            if source(0).is_some() && source(0) == source(1) {
                // A square: one element multiplied by itself, never `0 * inf`.
                let (low, high) = (product(a.lo, a.lo), product(a.hi, a.hi));
                let floor = if a.lo >= 0.0 {
                    low
                } else if a.hi <= 0.0 {
                    high
                } else {
                    0.0
                };
                Bounds::new(floor, low.max(high))
            } else {
                let contains_zero = |r: Bounds| r.lo <= 0.0 && 0.0 <= r.hi;
                let has_infinite = |r: Bounds| !r.lo.is_finite() || !r.hi.is_finite();
                if (contains_zero(a) && has_infinite(b)) || (contains_zero(b) && has_infinite(a)) {
                    None
                } else {
                    let corners = [
                        product(a.lo, b.lo),
                        product(a.lo, b.hi),
                        product(a.hi, b.lo),
                        product(a.hi, b.hi),
                    ];
                    if corners.iter().any(|c| c.is_nan()) {
                        None
                    } else {
                        Bounds::new(
                            corners.into_iter().fold(f64::INFINITY, f64::min),
                            corners.into_iter().fold(f64::NEG_INFINITY, f64::max),
                        )
                    }
                }
            }
        }
        OpKind::Binary(ElementwiseBinOp::Max) => {
            let (a, b) = (at(0)?, at(1)?);
            Bounds::new(a.lo.max(b.lo), a.hi.max(b.hi))
        }
        OpKind::Binary(ElementwiseBinOp::Ge) => Bounds::new(0.0, 1.0),
        OpKind::Unary(ElementwiseUnOp::Neg) => {
            let a = at(0)?;
            Bounds::new(-a.hi, -a.lo)
        }
        OpKind::Unary(ElementwiseUnOp::Exp) => {
            let a = at(0)?;
            let mut out = Bounds::new(a.lo.exp(), a.hi.exp())?;
            out.lanes = a.lanes.and_then(|lanes| {
                let floor = lanes.floor.exp();
                (!floor.is_nan()).then_some(Lanes { floor, ..lanes })
            });
            Some(out)
        }
        OpKind::Unary(ElementwiseUnOp::Sqrt) => {
            let a = at(0)?;
            if a.lo >= 0.0 {
                Bounds::new(a.lo.sqrt(), a.hi.sqrt())
            } else {
                None
            }
        }
        OpKind::Reduce { op, axis, .. } => {
            let a = at(0)?;
            let extent = source(0).and_then(|id| graph.aval(id).shape.get(*axis).copied());
            // The greatest element of a reduced lane: at least any floor the lanes of this axis have.
            let lanes = a.lanes.filter(|lanes| lanes.axis == *axis);
            let peak = lanes.map_or(a.lo, |lanes| a.lo.max(lanes.floor));
            match (op, extent.filter(|&n| n > 0)) {
                (RedOp::Max, Some(_)) => Bounds::new(peak, a.hi),
                (RedOp::Sum, Some(extent)) => {
                    if extent >= 2 && a.lo == f64::NEG_INFINITY && a.hi == f64::INFINITY {
                        None
                    } else {
                        let n = extent as f64;
                        // A sum of values none of which is negative is at least the greatest of them.
                        let floor = if a.lo >= 0.0 { peak } else { product(n, a.lo) };
                        Bounds::new(floor, product(n, a.hi))
                    }
                }
                _ => None,
            }
        }
        OpKind::Cast {
            to: DType::F16 | DType::F32,
        } => match source(0) {
            // An F32 input the region converts: the device refuses a value outside the contract's range before
            // every replay, and a weight outside it as it is written.
            Some(id) if producers[id].is_none() && graph.aval(id).dtype == DType::F32 => {
                let contract = caps.narrowing?;
                let edge = f64::from(contract.max_magnitude);
                Bounds::new(-edge, edge)
            }
            Some(id) if matches!(graph.aval(id).dtype, DType::F16 | DType::F32) => at(0),
            _ => None,
        },
        OpKind::Reshape { .. }
        | OpKind::Transpose { .. }
        | OpKind::Slice { .. }
        | OpKind::Broadcast { .. }
        | OpKind::Gather { .. } => Some(Bounds {
            lanes: None,
            ..at(0)?
        }),
        OpKind::Concat { .. } => {
            let mut merged: Option<Bounds> = None;
            for index in 0..eqn.inputs.len() {
                let next = at(index)?;
                merged = Some(match merged {
                    Some(prev) => prev.union(next)?,
                    None => next,
                });
            }
            merged
        }
        _ => None,
    };
    bounds.map(|bounds| bounds.flushed(dtype))
}

/// The index of the equation that defines each value of `graph`.
fn producers_of(graph: &Graph) -> ValueTable<Option<usize>> {
    let mut producers = ValueTable::filled(graph.values().len(), None);
    for (index, eqn) in graph.eqns().iter().enumerate() {
        producers[eqn.out] = Some(index);
    }
    producers
}

/// The value under the square root `divisor` is, if it is one: the root's operand, found through the movement and
/// conversion equations between the root and the divide.
fn radicand_of(
    graph: &Graph,
    producers: &ValueTable<Option<usize>>,
    divisor: ValueId,
) -> Option<Atom> {
    let eqn = &graph.eqns()[producers[divisor]?];
    match eqn.op {
        OpKind::Unary(ElementwiseUnOp::Sqrt) => eqn.inputs.first().copied(),
        OpKind::Cast { .. }
        | OpKind::Reshape { .. }
        | OpKind::Transpose { .. }
        | OpKind::Slice { .. }
        | OpKind::Broadcast { .. } => match eqn.inputs.first() {
            Some(&Atom::Value(source)) => radicand_of(graph, producers, source),
            _ => None,
        },
        _ => None,
    }
}

/// How the device lowers `eqn`, a divide, when its divisor is admitted.
///
/// - A literal divisor whose value and reciprocal are finite in the width it is read in lowers to [`VpuOp::Divide`].
/// - A square-root divisor whose radicand is proven in `[2^-13, 65504]` lowers to [`VpuOp::Divide`].
/// - A computed divisor proven in `[2^-13, 2^14]` lowers to [`VpuOp::Divide`].
/// - A computed divisor proven in `[2^-13, 65504]` (with upper bound above `2^14`) lowers to
///   `VpuOp::ScaledDivide { negative: false }`, and one proven in `[-65504, -2^-13]` lowers to
///   `VpuOp::ScaledDivide { negative: true }`.
///
/// # Errors
///
/// [`Capability::DivisorRange`] for a literal outside the finite-reciprocal range and a computed divisor the graph
/// does not prove inside `[2^-13, 65504]` or `[-65504, -2^-13]`; [`Capability::RadicandRange`] for a square-root
/// divisor over a value it does not prove inside `[2^-13, 65504]`.
pub(crate) fn admit_divisor(graph: &Graph, caps: &VpuCaps, eqn: &Eqn) -> Result<VpuOp, Capability> {
    let refused = Capability::DivisorRange {
        floor_log2: DIVISOR_FLOOR_LOG2,
        ceiling: DIVISOR_CEILING,
    };
    let dtype = graph.aval(eqn.out).dtype;
    let divisor = match eqn.inputs.get(1) {
        Some(&Atom::Lit(scalar)) if admitted_literal_divisor(scalar, dtype) => {
            return Ok(VpuOp::Divide);
        }
        Some(&Atom::Value(divisor)) => divisor,
        _ => return Err(refused),
    };
    let producers = producers_of(graph);
    // A divisor no equation defines is an input, which nothing here bounds.
    let Some(last) = producers[divisor] else {
        return Err(refused);
    };
    // One forward pass: equations are in definition order, so every operand's bounds are known when its reader's
    // are computed.
    let mut known = ValueTable::filled(graph.values().len(), None);
    for eqn in &graph.eqns()[..=last] {
        known[eqn.out] = transfer(graph, caps, &producers, &known, eqn);
    }
    if let Some(radicand) = radicand_of(graph, &producers, divisor) {
        let proven = match radicand {
            Atom::Value(id) => known[id],
            Atom::Lit(scalar) => {
                let value = literal(scalar, dtype);
                Bounds::new(value, value).map(|bounds| bounds.flushed(dtype))
            }
        };
        let floor = f64::from(RADICAND_FLOOR_LOG2).exp2();
        let ceiling = f64::from(RADICAND_CEILING);
        return if proven.is_some_and(|p| p.lo >= floor && p.hi <= ceiling) {
            Ok(VpuOp::Divide)
        } else {
            Err(Capability::RadicandRange {
                floor_log2: RADICAND_FLOOR_LOG2,
                ceiling: RADICAND_CEILING,
            })
        };
    }
    let Some(proven) = known[divisor] else {
        return Err(refused);
    };
    let floor = f64::from(DIVISOR_FLOOR_LOG2).exp2();
    let direct_ceiling = f64::from(DIVISOR_DIRECT_CEILING_LOG2).exp2();
    let ceiling = f64::from(DIVISOR_CEILING);
    if proven.lo >= floor && proven.hi <= direct_ceiling {
        Ok(VpuOp::Divide)
    } else if proven.lo >= floor && proven.hi <= ceiling {
        Ok(VpuOp::ScaledDivide { negative: false })
    } else if proven.hi <= -floor && proven.lo >= -ceiling {
        Ok(VpuOp::ScaledDivide { negative: true })
    } else {
        Err(refused)
    }
}
