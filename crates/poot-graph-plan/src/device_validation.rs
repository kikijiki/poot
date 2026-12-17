//! Device witness admission for validation-bearing graphs (Card 375b).
//!
//! A device executor computes validation witnesses with its own kernels. A packet judges the values that
//! backend computed and would publish (Spec 375, self-consistent gating). This module admits only witness
//! heads whose computation is exact on any IEEE-conforming device: after an ordered `Ge` observation, every
//! lane stays a small integer, so reduction order, parallel sums, and FMA contraction cannot change the
//! packet bits.
//!
//! The admission is a structural classifier. `witness_op` maps every `OpKind`, `ElementwiseBinOp`, `RedOp`, and
//! `DType` with an exhaustive `match` and no wildcard arm, so a new operation does not compile until it is
//! classified.

use crate::graph_validation::{ValidationPacketPlan, ValidationPacketSource};
use poot_graph_ir::{Atom, Eqn, Graph, Scalar, ValidationPacketLayout, ValueId, ValueTable};
use poot_graph_ir::{ElementwiseBinOp, OpKind, RedOp};
use poot_kernel_ir::{Body, COLLECTIVE_LANES, WmmaDtype};
use poot_kernelgen::{BodyUse, FragmentUse, KernelRequirements, UnmeasurableLds};
use poot_target::{
    DeviceCaps, FragmentDtype, FragmentShape, MatrixUnits, Queried, SubgroupSupport,
};
use poot_tensor::DType;

use crate::PlanError;

/// The largest lane magnitude a witness head may reach. Every integer up to 2^24 is exact in f32.
pub(crate) const DEVICE_WITNESS_MAGNITUDE_BOUND: u64 = 1 << 24;

/// Why a validation value is not a canonical device witness.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum DeviceWitnessRejection {
    /// The value is a graph input, which no device kernel computes.
    #[error("{value} is a graph input, not a device computation")]
    GraphInput {
        /// The witness value that was rejected.
        value: ValueId,
    },
    /// The value's dtype cannot hold an exact count.
    #[error("{value} has dtype {dtype}, which cannot hold an exact count")]
    Dtype {
        /// The witness value that was rejected.
        value: ValueId,
        /// The offending dtype.
        dtype: DType,
    },
    /// The value's producing op has no exact witness-head role.
    #[error("{value} is produced by {op}, which has no exact witness-head role")]
    UnsupportedOp {
        /// The witness value that was rejected.
        value: ValueId,
        /// Display name of the producing op.
        op: String,
    },
    /// A cast between dtypes other than F32 and I32.
    #[error("{value} casts {from} to {to}; only F32 and I32 counts are exact")]
    CastDtype {
        /// The witness value that was rejected.
        value: ValueId,
        /// The operand dtype of the cast.
        from: DType,
        /// The result dtype of the cast.
        to: DType,
    },
    /// The value uses a literal that is not an integer of magnitude at most 2^24.
    #[error("{value} uses literal {literal:?}, which is not an integer of magnitude at most 2^24")]
    Literal {
        /// The witness value that was rejected.
        value: ValueId,
        /// The offending literal.
        literal: Scalar,
    },
    /// The value's proven magnitude exceeds [`DEVICE_WITNESS_MAGNITUDE_BOUND`].
    #[error("{value} can reach magnitude {bound}, above the exact bound 2^24")]
    Bound {
        /// The witness value that was rejected.
        value: ValueId,
        /// The proven upper bound on the value's lane magnitude.
        bound: u64,
    },
    /// Computing the value's magnitude bound overflowed `u64`.
    #[error("the magnitude bound of {value} overflowed u64")]
    BoundOverflow {
        /// The witness value that was rejected.
        value: ValueId,
    },
    /// The value reduces an axis its operand does not have.
    #[error("{value} reduces axis {axis}, which its operand does not have")]
    ReduceAxis {
        /// The witness value that was rejected.
        value: ValueId,
        /// The out-of-range axis.
        axis: usize,
    },
}

/// The role one operation plays in a witness head.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WitnessOp {
    /// An ordered comparison: 0 or 1 for any operands, including NaN.
    Observation,
    Add,
    Sub,
    Mul,
    Max,
    /// A true select of one branch: the bound is the larger branch bound whatever the condition.
    Select,
    ReduceSum {
        axis: usize,
    },
    ReduceMax,
    /// F32 <-> I32 of a count.
    Cast {
        to: DType,
    },
    /// Rearranges lanes without changing any value.
    Movement,
    Unsupported,
}

fn witness_bin_op(op: ElementwiseBinOp) -> WitnessOp {
    match op {
        ElementwiseBinOp::Ge | ElementwiseBinOp::GeU => WitnessOp::Observation,
        ElementwiseBinOp::Add => WitnessOp::Add,
        ElementwiseBinOp::Sub => WitnessOp::Sub,
        ElementwiseBinOp::Mul => WitnessOp::Mul,
        ElementwiseBinOp::Max => WitnessOp::Max,
        // Division/remainder and bitwise operations do not preserve the count domain.
        ElementwiseBinOp::Div
        | ElementwiseBinOp::RemU
        | ElementwiseBinOp::And
        | ElementwiseBinOp::Or
        | ElementwiseBinOp::Xor
        | ElementwiseBinOp::Shl
        | ElementwiseBinOp::Shr => WitnessOp::Unsupported,
    }
}

fn witness_red_op(op: RedOp, axis: usize) -> WitnessOp {
    match op {
        RedOp::Sum => WitnessOp::ReduceSum { axis },
        RedOp::Max => WitnessOp::ReduceMax,
    }
}

fn count_dtype(dtype: DType) -> bool {
    match dtype {
        DType::F32 | DType::I32 => true,
        DType::BF16 | DType::F16 | DType::I8 | DType::E4M3FN => false,
        DType::Bool
        | DType::U8
        | DType::I16
        | DType::U16
        | DType::U32
        | DType::I64
        | DType::U64
        | DType::F64
        | DType::E8M0 => unreachable!(
            "{dtype:?} is a checkpoint-storage-only dtype; no traced graph value declares it"
        ),
    }
}

fn witness_op(op: &OpKind) -> WitnessOp {
    match op {
        OpKind::Binary(op) => witness_bin_op(*op),
        OpKind::Select => WitnessOp::Select,
        OpKind::Reduce { op, axis, .. } => witness_red_op(*op, *axis),
        OpKind::Cast { to } => WitnessOp::Cast { to: *to },
        OpKind::Reshape { .. }
        | OpKind::Transpose { .. }
        | OpKind::Slice { .. }
        | OpKind::Broadcast { .. }
        | OpKind::Concat { .. } => WitnessOp::Movement,
        // Unary operations are transcendental, rounding, or bitwise; gather and scatter read a data-dependent
        // lane; contractions, attention, quantization, and fused regions may reassociate or contract.
        OpKind::Unary(_)
        | OpKind::Gather { .. }
        | OpKind::ScatterUpdate
        | OpKind::MatMul { .. }
        | OpKind::PackedDequant { .. }
        | OpKind::QuantizeActivationQ8_1
        | OpKind::PackedContraction { .. }
        | OpKind::PackedRowGather { .. }
        | OpKind::DenseContraction { .. }
        | OpKind::GroupedDenseContraction { .. }
        | OpKind::DenseRowGather { .. }
        | OpKind::ContractionEpilogue { .. }
        | OpKind::SiblingContraction { .. }
        | OpKind::ArgTopK { .. }
        | OpKind::ExpertGroup { .. }
        | OpKind::IndexedMatMul { .. }
        | OpKind::DynamicUpdateSlice { .. }
        | OpKind::Fused(_)
        | OpKind::FusedRow(_)
        | OpKind::SideOutput { .. }
        | OpKind::Attention(_)
        | OpKind::Rope { .. }
        | OpKind::Scan(_)
        | OpKind::BlockTopK(_)
        | OpKind::StableRank(_)
        | OpKind::SelectedAttention(_)
        | OpKind::AllReduce { .. }
        | OpKind::AllGather { .. }
        | OpKind::Iota { .. }
        | OpKind::RandomUniform { .. }
        | OpKind::SampleToken { .. } => WitnessOp::Unsupported,
    }
}

struct WitnessWalk<'g> {
    graph: &'g Graph,
    producers: ValueTable<Option<&'g Eqn>>,
    bounds: ValueTable<Option<u64>>,
}

impl<'g> WitnessWalk<'g> {
    fn new(graph: &'g Graph) -> Self {
        let mut producers = ValueTable::filled(graph.values().len(), None);
        for eqn in graph.eqns() {
            producers[eqn.out] = Some(eqn);
        }
        Self {
            graph,
            producers,
            bounds: ValueTable::filled(graph.values().len(), None),
        }
    }

    fn checked(value: ValueId, bound: Option<u64>) -> Result<u64, DeviceWitnessRejection> {
        match bound {
            Some(bound) if bound <= DEVICE_WITNESS_MAGNITUDE_BOUND => Ok(bound),
            Some(bound) => Err(DeviceWitnessRejection::Bound { value, bound }),
            None => Err(DeviceWitnessRejection::BoundOverflow { value }),
        }
    }

    fn operand(&mut self, value: ValueId, operand: &Atom) -> Result<u64, DeviceWitnessRejection> {
        match *operand {
            Atom::Value(input) => self.bound(input),
            Atom::Lit(literal) => {
                let magnitude = match literal {
                    Scalar::I32(v) => Some(u64::from(v.unsigned_abs())),
                    Scalar::F32(v) if v.is_finite() && v.fract() == 0.0 => Some(v.abs() as u64),
                    Scalar::F32(_) => None,
                };
                magnitude
                    .filter(|&magnitude| magnitude <= DEVICE_WITNESS_MAGNITUDE_BOUND)
                    .ok_or(DeviceWitnessRejection::Literal { value, literal })
            }
        }
    }

    fn operands(&mut self, eqn: &Eqn) -> Result<Vec<u64>, DeviceWitnessRejection> {
        eqn.inputs
            .iter()
            .map(|operand| self.operand(eqn.out, operand))
            .collect()
    }

    /// The static magnitude bound of a count-domain value, or why it is not one.
    fn bound(&mut self, value: ValueId) -> Result<u64, DeviceWitnessRejection> {
        if let Some(bound) = self.bounds[value] {
            return Ok(bound);
        }
        // Every value in a head holds an exact count, so its own dtype must be able to represent one.
        // Checked per value, not only where a `Cast` names a dtype, so the invariant is local.
        let dtype = self.graph.aval(value).dtype;
        if !count_dtype(dtype) {
            return Err(DeviceWitnessRejection::Dtype { value, dtype });
        }
        let eqn = self.producers[value].ok_or(DeviceWitnessRejection::GraphInput { value })?;
        let bound = match witness_op(&eqn.op) {
            WitnessOp::Observation => 1,
            WitnessOp::Add | WitnessOp::Sub => {
                let bounds = self.operands(eqn)?;
                Self::checked(
                    value,
                    bounds.iter().try_fold(0u64, |sum, &b| sum.checked_add(b)),
                )?
            }
            WitnessOp::Mul => {
                let bounds = self.operands(eqn)?;
                Self::checked(
                    value,
                    bounds
                        .iter()
                        .try_fold(1u64, |product, &b| product.checked_mul(b)),
                )?
            }
            WitnessOp::Max | WitnessOp::ReduceMax | WitnessOp::Movement => {
                self.operands(eqn)?.into_iter().max().unwrap_or(0)
            }
            WitnessOp::Select => {
                let bounds = self.operands(eqn)?;
                let &[_condition, if_true, if_false] = bounds.as_slice() else {
                    return Err(DeviceWitnessRejection::UnsupportedOp {
                        value,
                        op: eqn.op.name(),
                    });
                };
                if_true.max(if_false)
            }
            WitnessOp::ReduceSum { axis } => {
                let bounds = self.operands(eqn)?;
                let extent = match eqn.inputs.first() {
                    Some(Atom::Value(input)) => self
                        .graph
                        .aval(*input)
                        .shape
                        .get(axis)
                        .copied()
                        .ok_or(DeviceWitnessRejection::ReduceAxis { value, axis })?,
                    _ => return Err(DeviceWitnessRejection::ReduceAxis { value, axis }),
                };
                Self::checked(
                    value,
                    bounds
                        .first()
                        .copied()
                        .and_then(|bound| bound.checked_mul(extent as u64)),
                )?
            }
            WitnessOp::Cast { to } => {
                let from = match eqn.inputs.first() {
                    Some(Atom::Value(input)) => self.graph.aval(*input).dtype,
                    Some(Atom::Lit(literal)) => literal.dtype(),
                    None => to,
                };
                if !count_dtype(from) || !count_dtype(to) {
                    return Err(DeviceWitnessRejection::CastDtype { value, from, to });
                }
                self.operands(eqn)?.into_iter().max().unwrap_or(0)
            }
            WitnessOp::Unsupported => {
                return Err(DeviceWitnessRejection::UnsupportedOp {
                    value,
                    op: eqn.op.name(),
                });
            }
        };
        self.bounds[value] = Some(bound);
        Ok(bound)
    }
}

/// Admit every validation declaration in `graph` as a canonical device witness, on the unfused
/// graph. [`compile`](crate::compile) calls this immediately before `fuse`: fusion folds a witness
/// producer chain into one `OpKind::Fused` region, which this structural classifier does not see
/// through, so the walk must run on the graph the classifier is defined over. A graph with no
/// validation declarations returns immediately, with no walk.
pub(crate) fn admit_device_witnesses(graph: &Graph) -> Result<(), PlanError> {
    if graph.witnesses().next().is_none() {
        return Ok(());
    }
    let mut walk = WitnessWalk::new(graph);
    for validation in graph.witnesses() {
        walk.bound(validation.value).map_err(|reason| {
            PlanError::ValidationWitnessNotCanonical {
                id: validation.id,
                value: validation.value,
                reason,
            }
        })?;
    }
    Ok(())
}

/// The declaration-ordered packet plan for any validation channel.
pub(crate) fn validation_packet_plan(graph: &Graph) -> ValidationPacketPlan {
    let layout = ValidationPacketLayout::for_graph(graph);
    let sources = graph
        .witnesses()
        .zip(&layout.entries)
        .map(|(validation, entry)| ValidationPacketSource {
            value: validation.value,
            first_lane: entry.first_lane,
            lane_count: entry.lane_count,
        })
        .collect();
    ValidationPacketPlan { layout, sources }
}

/// Why a planned kernel cannot run on a device: its body, launch or declared requirements need more
/// than the device's [`DeviceCaps`] state, or need something the caps cannot confirm.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum ResourceRefusal {
    /// The body's workgroup memory cannot be measured, so no limit can be proven.
    #[error(transparent)]
    UnmeasurableLds(#[from] UnmeasurableLds),
    /// The body uses a matrix fragment without declaring a subgroup requirement.
    #[error("the body uses the {fragment:?} matrix fragment but declares no subgroup requirement")]
    FragmentWithoutSubgroup {
        /// The fragment the body uses.
        fragment: FragmentUse,
    },
    /// None of the device's matrix units runs the fragment the body uses.
    #[error("the device's matrix units {matrix_units:?} do not run the {fragment:?} fragment")]
    FragmentUnsupported {
        /// The fragment the body uses.
        fragment: FragmentUse,
        /// What the device reports about its matrix units.
        matrix_units: Box<MatrixUnits>,
    },
    /// The device does not expose its matrix hardware through its API, so the fragment is unproven.
    #[error(
        "the device's matrix hardware is not exposed by its API, so the {fragment:?} fragment is unproven"
    )]
    FragmentCapabilityUnknown {
        /// The fragment the body uses.
        fragment: FragmentUse,
    },
    /// The kernel needs subgroups but the device has no subgroup support.
    #[error("the kernel needs {lanes}-lane subgroups and the device has no subgroup support")]
    SubgroupAbsent {
        /// The subgroup width the kernel needs, in lanes.
        lanes: u32,
    },
    /// The kernel needs subgroups and the device's subgroup support is not exposed by its API.
    #[error(
        "the kernel needs {lanes}-lane subgroups and the device's subgroup support is not exposed by its API"
    )]
    SubgroupUnknown {
        /// The subgroup width the kernel needs, in lanes.
        lanes: u32,
    },
    /// The kernel's subgroup width is outside the range the device runs.
    #[error("the kernel needs {lanes}-lane subgroups; the device runs {min_size} to {max_size}")]
    SubgroupSize {
        /// The subgroup width the kernel needs, in lanes.
        lanes: u32,
        /// The smallest subgroup width the device runs, in lanes.
        min_size: u32,
        /// The largest subgroup width the device runs, in lanes.
        max_size: u32,
    },
    /// The workgroup is not a whole number of subgroups.
    #[error(
        "the {invocations}-invocation workgroup is not a whole number of {lanes}-lane subgroups"
    )]
    WorkgroupNotSubgroupMultiple {
        /// The workgroup's total invocation count.
        invocations: u64,
        /// The subgroup width, in lanes.
        lanes: u32,
    },
    /// A workgroup axis has extent zero.
    #[error("workgroup axis {axis} has extent zero")]
    WorkgroupExtentZero {
        /// The zero-extent axis.
        axis: usize,
    },
    /// A workgroup axis exceeds the device's per-axis limit.
    #[error("workgroup axis {axis} extent {size} exceeds the device limit {limit}")]
    WorkgroupDimension {
        /// The offending axis.
        axis: usize,
        /// The kernel's extent on that axis.
        size: u32,
        /// The device's limit for that axis.
        limit: u32,
    },
    /// The workgroup's total invocations exceed the device limit.
    #[error("the {invocations}-invocation workgroup exceeds the device limit {limit}")]
    WorkgroupInvocations {
        /// The workgroup's total invocation count.
        invocations: u64,
        /// The device's limit on invocations per workgroup.
        limit: u32,
    },
    /// The body shuffles between lanes and the device may run subgroups narrower than the 32 lanes a shuffle
    /// mask can reach.
    #[error(
        "the body shuffles between lanes of a {COLLECTIVE_LANES}-lane run; the device may run subgroups of {min_size} lanes"
    )]
    ShuffleSubgroupTooNarrow {
        /// The smallest subgroup the device can run, in lanes.
        min_size: u32,
    },
    /// The body shuffles between lanes and its X extent is not a whole number of lane runs, so the last run
    /// has lanes whose partners do not exist.
    #[error(
        "the body shuffles between lanes of a {COLLECTIVE_LANES}-lane run; its workgroup X extent {extent} is not a multiple of it"
    )]
    ShuffleWorkgroupExtent {
        /// The workgroup's X extent, in lanes.
        extent: u32,
    },
    /// The body computes in 64-bit floats and the device was not opened with that shader feature.
    #[error(
        "the body computes in 64-bit floats; the device was not opened with the float64 shader feature"
    )]
    Float64Unavailable,
    /// The body uses 4-way signed 8-bit dot-accumulate (`Rvalue::Dot4I8Signed`) and the device
    /// does not expose integer dot product support.
    #[error(
        "the body uses 4-way signed 8-bit dot-accumulate; the device does not expose the integer dot product shader feature"
    )]
    IntegerDotUnavailable,
    /// The body's static workgroup memory exceeds what the device offers.
    #[error(
        "the body declares {needed} bytes of static workgroup memory; the device offers {available}"
    )]
    StaticLds {
        /// Bytes of static workgroup memory the body declares.
        needed: u64,
        /// Bytes of workgroup memory the device offers.
        available: u32,
    },
}

/// Check one kernel against `caps` before any loader sees it. `body` states the resources the kernel
/// uses; `declared` states what the body cannot (see [`KernelRequirements`]). The
/// resources the body states are measured from it, so a declaration that understates one is refused, not
/// believed. An `Unknown` subgroup or matrix-hardware capability cannot prove a requirement and refuses. The
/// launch's workgroup count is not checked here: a host folds an oversized 1-D launch onto Y (`fold_grid`), so
/// whether a count fits is that fold's rule, and the host refuses with its own typed `GridCap`.
pub(crate) fn validate_kernel_resources(
    body: &Body,
    declared: KernelRequirements,
    caps: &DeviceCaps,
) -> Result<(), ResourceRefusal> {
    let used = BodyUse::measure(body)?;
    let invocations: u64 = used
        .workgroup
        .iter()
        .map(|&extent| u64::from(extent))
        .product();

    if used.uses_float64 && !caps.shader_features.float64 {
        return Err(ResourceRefusal::Float64Unavailable);
    }
    if used.uses_integer_dot_product && !caps.shader_features.integer_dot_product {
        return Err(ResourceRefusal::IntegerDotUnavailable);
    }
    for &fragment in &used.fragments {
        if declared.subgroup_lanes.is_none() {
            return Err(ResourceRefusal::FragmentWithoutSubgroup { fragment });
        }
        check_fragment(fragment, caps.matrix_units)?;
    }
    if used.uses_shuffle {
        // A shuffle exchanges within an aligned run of COLLECTIVE_LANES lanes, which is a whole subgroup
        // only where every subgroup the device may run has at least that many lanes.
        let lanes = COLLECTIVE_LANES;
        match caps.subgroup {
            Queried::Unknown => return Err(ResourceRefusal::SubgroupUnknown { lanes }),
            Queried::Known(SubgroupSupport::Absent) => {
                return Err(ResourceRefusal::SubgroupAbsent { lanes });
            }
            Queried::Known(SubgroupSupport::Present { min_size, .. }) if min_size < lanes => {
                return Err(ResourceRefusal::ShuffleSubgroupTooNarrow { min_size });
            }
            Queried::Known(SubgroupSupport::Present { .. }) => {}
        }
        if !used.workgroup[0].is_multiple_of(lanes) {
            return Err(ResourceRefusal::ShuffleWorkgroupExtent {
                extent: used.workgroup[0],
            });
        }
    }
    if let Some(lanes) = declared.subgroup_lanes {
        match caps.subgroup {
            Queried::Unknown => return Err(ResourceRefusal::SubgroupUnknown { lanes }),
            Queried::Known(SubgroupSupport::Absent) => {
                return Err(ResourceRefusal::SubgroupAbsent { lanes });
            }
            Queried::Known(SubgroupSupport::Present { min_size, max_size }) => {
                if !(min_size..=max_size).contains(&lanes) {
                    return Err(ResourceRefusal::SubgroupSize {
                        lanes,
                        min_size,
                        max_size,
                    });
                }
            }
        }
        if !invocations.is_multiple_of(u64::from(lanes)) {
            return Err(ResourceRefusal::WorkgroupNotSubgroupMultiple { invocations, lanes });
        }
    }

    for (axis, &size) in used.workgroup.iter().enumerate() {
        if size == 0 {
            return Err(ResourceRefusal::WorkgroupExtentZero { axis });
        }
        let limit = caps.max_workgroup_size[axis];
        if size > limit {
            return Err(ResourceRefusal::WorkgroupDimension { axis, size, limit });
        }
    }
    if invocations > u64::from(caps.max_workgroup_invocations) {
        return Err(ResourceRefusal::WorkgroupInvocations {
            invocations,
            limit: caps.max_workgroup_invocations,
        });
    }
    if used.lds_bytes > u64::from(caps.lds_bytes) {
        return Err(ResourceRefusal::StaticLds {
            needed: used.lds_bytes,
            available: caps.lds_bytes,
        });
    }
    Ok(())
}

/// Whether a device's matrix units run `fragment`: a unit of the fragment's operand dtype and shape. A
/// device that reports f16 units only (RADV) refuses a bf16 fragment: the unit list is per dtype, not one
/// family flag. A device that cannot tell is a refusal naming that, not a guess.
fn check_fragment(
    fragment: FragmentUse,
    matrix_units: Queried<MatrixUnits>,
) -> Result<(), ResourceRefusal> {
    let Queried::Known(units) = matrix_units else {
        return Err(ResourceRefusal::FragmentCapabilityUnknown { fragment });
    };
    let shape = FragmentShape {
        m: fragment.shape.m.into(),
        n: fragment.shape.n.into(),
        k: fragment.shape.k.into(),
    };
    if fragment.dtype == WmmaDtype::S8 {
        return match units.int8_m16n16k16() {
            Some(config) if config.shape == shape => Ok(()),
            _ => Err(ResourceRefusal::FragmentUnsupported {
                fragment,
                matrix_units: Box::new(units),
            }),
        };
    }
    let dtype = match fragment.dtype {
        WmmaDtype::Bf16 => FragmentDtype::Bf16,
        WmmaDtype::F16 => FragmentDtype::F16,
        WmmaDtype::S8 => unreachable!("handled above"),
    };
    match units.config(dtype) {
        Some(config) if config.shape == shape => Ok(()),
        _ => Err(ResourceRefusal::FragmentUnsupported {
            fragment,
            matrix_units: Box::new(units),
        }),
    }
}

#[cfg(test)]
mod tests;
