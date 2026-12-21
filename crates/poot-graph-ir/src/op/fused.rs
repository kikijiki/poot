//! Fused elementwise and row regions: their operands, steps and typing.

use super::{
    DType, ElementwiseBinOp, ElementwiseUnOp, FusedOperandReason, OpKind, Operands, RedOp, Scalar,
    ShapeError, TensorType, fmt, narrowing_cast,
};

/// A scalar pointwise op inside a fused region (the subset G5a fuses). A composition of these over the region's
/// inputs lowers to one kernel that keeps every intermediate in registers.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum FusedOp {
    /// A [`ElementwiseUnOp`] step.
    Unary(ElementwiseUnOp),
    /// A [`ElementwiseBinOp`] step.
    Binary(ElementwiseBinOp),
    /// Pointwise `Select(cond, if_true, if_false)` with three operands: the bit pattern of `if_true` where the
    /// I32 condition word is nonzero, else of `if_false`. A select, never arithmetic: a NaN, Inf or `-0.0`
    /// in the unselected branch cannot reach the result and the selected one passes through bit for bit.
    Select,
    /// [`OpKind::Cast`] of one operand to `to`. A lowering reads a narrow (BF16, F16) region input and widens it
    /// in registers, so a norm scale or a bias that a region reads as F32 is never a separate dispatch and
    /// never an f32 copy of the stored weight.
    Cast {
        /// The dtype the operand is converted to.
        to: DType,
    },
}

impl FusedOp {
    /// The primitive op this step computes: the one definition [`FusedRegion::infer`], [`RowRegion::infer`]
    /// and [`crate::decompose`] share.
    pub fn kind(self) -> OpKind {
        match self {
            Self::Unary(op) => OpKind::Unary(op),
            Self::Binary(op) => OpKind::Binary(op),
            Self::Select => OpKind::Select,
            Self::Cast { to } => OpKind::Cast { to },
        }
    }
}

/// A local value of a fused region ([`FusedRegion`], [`RowRegion`]): its position in the region's own value
/// space, where locals `0..n_inputs` are the external inputs and `n_inputs + j` is the result of step `j`.
/// Distinct from [`crate::ValueId`] (a graph value), from a leaf or buffer index of a lowering, and from a
/// lane (a coordinate along a pack axis): each is a `usize` somewhere else, and none can stand for another.
///
/// ```compile_fail,E0308
/// use poot_graph_ir::FusedOperand;
///
/// let _ = FusedOperand::Local(3usize);
/// ```
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LocalId(usize);

impl LocalId {
    /// The local at `index` of its region's value space.
    pub const fn new(index: usize) -> Self {
        Self(index)
    }

    /// The position of this local in its region's value space.
    pub const fn index(self) -> usize {
        self.0
    }
}

impl fmt::Debug for LocalId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "l{}", self.0)
    }
}

impl fmt::Display for LocalId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// A lane of a packed I32 region input: a coordinate along the input's last axis, where each lane is one word of
/// a pack. Distinct from a [`LocalId`] (a region value) and from an element offset of a kernel: the same `usize`
/// elsewhere, and none can stand for another.
///
/// ```compile_fail,E0308
/// use poot_graph_ir::{FusedOperand, LocalId};
///
/// let _ = FusedOperand::PackLane { input: LocalId::new(0), lane: 1usize };
/// ```
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LaneId(usize);

impl LaneId {
    /// The lane at `index` along its input's last axis.
    pub const fn new(index: usize) -> Self {
        Self(index)
    }

    /// The position of this lane along the last axis.
    pub const fn index(self) -> usize {
        self.0
    }
}

impl fmt::Debug for LaneId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "lane{}", self.0)
    }
}

impl fmt::Display for LaneId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// An operand of a [`FusedStep`]: a local value id, or an inline literal captured from the source graph. Locals
/// `0..n_inputs` are the region's external inputs (matching the fused eqn's `inputs`, all `Atom::Value`, in
/// order); locals `n_inputs + j` are the result of step `j`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum FusedOperand {
    /// A local value: an external input (`0..n_inputs`) or an earlier step's result.
    Local(LocalId),
    /// An inline scalar literal captured from the source graph.
    Lit(Scalar),
    /// Last-axis lane of an external packed I32 input. The input tensor's last dimension is the pack
    /// width; this operand has a trailing unit axis.
    PackLane {
        /// The external packed input read.
        input: LocalId,
        /// The lane (index along the input's last axis) taken.
        lane: LaneId,
    },
}

/// One straight-line step of a fused region: `local[n_inputs + j] = op(inputs...)`.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct FusedStep {
    /// The pointwise operation this step computes.
    pub op: FusedOp,
    /// The step's operands, in the operation's operand order.
    pub inputs: Vec<FusedOperand>,
}

/// A fused elementwise region (G5): a straight-line SSA of pointwise steps over `n_inputs`
/// external inputs, produced by `poot-graph-plan`'s `fuse` pass and lowered to one synthesized kernel
/// (`poot_kernelgen::fused`) instead of one kernel per primitive. `output` is the local id of the region's
/// result (a step result, or degenerately an input). Every step's output shares the region's output shape;
/// inputs may broadcast on read.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct FusedRegion {
    /// The number of external inputs, which are locals `0..n_inputs`.
    pub n_inputs: usize,
    /// The steps in execution order; step `j` defines local `n_inputs + j`.
    pub steps: Vec<FusedStep>,
    /// The local that is the region's result.
    pub output: LocalId,
    /// When non-empty, the equation output is the last-axis concatenation of these locals, each of
    /// which has a trailing unit axis. Empty means the single [`Self::output`] local.
    pub pack: Vec<LocalId>,
}

impl FusedRegion {
    /// Whether external input `input` is read: by a step, or as the region's output.
    pub fn reads_input(&self, input: LocalId) -> bool {
        self.output == input
            || self.steps.iter().any(|step| {
                step.inputs
                    .iter()
                    .any(|operand| matches!(operand, FusedOperand::Local(local) if *local == input))
            })
    }

    /// Whether a [`FusedOp::Cast`] step reads external input `input`: the input a lowering widens as it reads it.
    pub fn widens_input(&self, input: LocalId) -> bool {
        self.steps.iter().any(|step| {
            matches!(step.op, FusedOp::Cast { .. })
                && matches!(step.inputs.as_slice(), [FusedOperand::Local(local)] if *local == input)
        })
    }

    /// The two-byte float the region's result is narrowed to by its last step (POOT-1448): a `Cast` to `BF16` or
    /// `F16` of the region's f32 result, which [`Self::narrowing_output`] appends so that the kernel computing the
    /// value rounds it once and stores it narrow. `None` for a region whose output is not that last step.
    pub fn narrowed_output(&self) -> Option<DType> {
        let last = self.steps.last()?;
        if !self.pack.is_empty() || self.output.index() != self.n_inputs + self.steps.len() - 1 {
            return None;
        }
        narrowing_cast(last.op)
    }

    /// This region with its result narrowed to `to` (`BF16` or `F16`) by a final `Cast` step
    /// ([`Self::narrowed_output`]).
    pub fn narrowing_output(mut self, to: DType) -> Self {
        self.steps.push(FusedStep {
            op: FusedOp::Cast { to },
            inputs: vec![FusedOperand::Local(self.output)],
        });
        self.output = LocalId::new(self.n_inputs + self.steps.len() - 1);
        self
    }

    /// The type of every local, threading the input types through the steps: the `n_inputs` external inputs
    /// first (`ins`, in order), then each step's result. Mirrors how the un-fused chain would infer.
    #[deny(clippy::expect_used, clippy::panic, clippy::unwrap_used)]
    pub fn local_types(&self, ins: &[TensorType]) -> Result<Vec<TensorType>, ShapeError> {
        if ins.len() != self.n_inputs {
            return Err(ShapeError::Arity {
                expected: self.n_inputs,
                got: ins.len(),
            });
        }
        let mut locals: Vec<TensorType> = ins.to_vec();
        for step in &self.steps {
            let mut in_tys = Vec::with_capacity(step.inputs.len());
            for o in &step.inputs {
                in_tys.push(match o {
                    FusedOperand::Local(id) => local_ty(&locals, *id)?.clone(),
                    FusedOperand::Lit(s) => s.ty(),
                    FusedOperand::PackLane { input, lane } => {
                        let source = ins.get(input.index()).ok_or(ShapeError::FusedOperand(
                            FusedOperandReason::PackLaneInput {
                                input: *input,
                                inputs: ins.len(),
                            },
                        ))?;
                        pack_lane_ty(source, *input, *lane)?
                    }
                });
            }
            let is_literal =
                |index: usize| matches!(step.inputs.get(index), Some(FusedOperand::Lit(_)));
            let ty = step.op.kind().infer(Operands::new(&in_tys, &is_literal))?;
            locals.push(ty);
        }
        Ok(locals)
    }

    /// The output type: [`Self::local_types`] read at the output local, or at the packed lanes. `ins` are the
    /// `n_inputs` external input types, in order.
    #[deny(clippy::expect_used, clippy::panic, clippy::unwrap_used)]
    pub fn infer(&self, ins: &[TensorType]) -> Result<TensorType, ShapeError> {
        let locals = self.local_types(ins)?;
        let Some(&first_local) = self.pack.first() else {
            return Ok(local_ty(&locals, self.output)?.clone());
        };
        let first = local_ty(&locals, first_local)?;
        let Some((&1, leading)) = first.shape.split_last() else {
            let mut unit = first.shape.clone();
            match unit.last_mut() {
                Some(last) => *last = 1,
                None => unit.push(1),
            }
            return Err(ShapeError::FusedPack {
                local: first_local,
                expected: Box::new(TensorType::new(unit, first.dtype)),
                actual: Box::new(first.clone()),
            });
        };
        for &id in &self.pack {
            let member = local_ty(&locals, id)?;
            if member != first {
                return Err(ShapeError::FusedPack {
                    local: id,
                    expected: Box::new(first.clone()),
                    actual: Box::new(member.clone()),
                });
            }
        }
        let mut shape = leading.to_vec();
        shape.push(self.pack.len());
        Ok(TensorType::new(shape, first.dtype))
    }
}

/// The type of fused-region local `id`, or the typed fault for a local the region does not define.
pub(super) fn local_ty(locals: &[TensorType], id: LocalId) -> Result<&TensorType, ShapeError> {
    locals.get(id.index()).ok_or(ShapeError::FusedOperand(
        FusedOperandReason::LocalNotDefined {
            local: id,
            defined: locals.len(),
        },
    ))
}

/// The type a [`FusedOperand::PackLane`] of external input `input` (type `source`) reads: the source with
/// its last axis reduced to the one lane.
pub(super) fn pack_lane_ty(
    source: &TensorType,
    input: LocalId,
    lane: LaneId,
) -> Result<TensorType, ShapeError> {
    let mut shape = source.shape.clone();
    match shape.last_mut() {
        Some(width) if lane.index() < *width => *width = 1,
        other => {
            return Err(ShapeError::FusedOperand(
                FusedOperandReason::PackLaneWidth {
                    input,
                    lane,
                    width: other.map_or(0, |width| *width),
                },
            ));
        }
    }
    Ok(TensorType::new(shape, source.dtype))
}

/// One step of a row-wise fused region ([`RowRegion`]): a pointwise op (a Map over the row, or a Scalar
/// op on per-row reduction results - the synthesizer tells them apart by shape), a last-axis reduction, or
/// a post-projection row reshape, half-split rotary embedding, or in-place state-write sink.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum RowStep {
    /// A pointwise step.
    Pointwise {
        /// The pointwise operation.
        op: FusedOp,
        /// The operands, in the operation's operand order.
        inputs: Vec<FusedOperand>,
    },
    /// A `keepdim` reduction over the region's last (row) axis: a row `[.,N]` value -> a scalar `[.,1]`.
    Reduce {
        /// The reduction combiner.
        op: RedOp,
        /// The row value reduced.
        input: FusedOperand,
    },
    /// Equal-numel reshape of a row local preserving the last-axis row width `D`.
    Reshape {
        /// The reshaped row local.
        input: LocalId,
        /// Target shape (same element count and last extent `D`).
        shape: Vec<usize>,
    },
    /// Half-split rotary position embedding (`OpKind::Rope { rot }`) over the leading `rot` channels.
    Rope {
        /// The rotated row local.
        input: LocalId,
        /// Cosine table external input.
        cos: LocalId,
        /// Sine table external input.
        sin: LocalId,
        /// Even number of leading rotated channels (`2 <= rot <= D`).
        rot: usize,
    },
    /// In-place single-position slice update into carried state `base` along `axis` at `index`
    /// (`OpKind::DynamicUpdateSlice` semantics, including F32 -> BF16/F16 narrowing on store).
    WriteSlice {
        /// Carried state base (external input `LocalId`).
        base: LocalId,
        /// Row tensor to write (unit extent along `axis`, last extent `D`).
        update: LocalId,
        /// Start coordinate along `axis` (0-D `I32` external input or `Scalar::I32` literal).
        index: FusedOperand,
        /// Axis of `base` updated at `index`.
        axis: usize,
    },
    /// In-place single-row paged scatter into carried state `base` at `slots` (`OpKind::ScatterUpdate`
    /// semantics, including F32 -> BF16/F16 narrowing on store).
    ScatterRows {
        /// Carried state pool `[Pool, ..rest, D]` (external input `LocalId`).
        base: LocalId,
        /// Row tensor `[1, ..rest, D]` written into the pool.
        src: LocalId,
        /// `[1]` `I32` slot index vector (external input `LocalId`).
        slots: LocalId,
    },
}

/// A row-wise (reduction-rooted) fused region (G5b): all values are rows `[.,N]` over the reduction axis or
/// per-row scalars `[.,1]`, mixing last-axis reductions with the pointwise ops feeding and consuming them.
/// Lowered to one kernel that processes one row at a time, computing each reduction into a register and
/// recomputing the pointwise chain per pass (one-pass RMSNorm, fused softmax). The pointwise [`FusedRegion`]
/// is the no-reduction case.
///
/// Any local can be an output, a row or a per-row scalar (POOT-1456): `output` is the equation's own value, and
/// each of `side_outputs` is one more value the same kernel writes, which the graph names by the one
/// [`OpKind::SideOutput`] equation that projects it. One kernel then writes a normalized row and its per-row
/// scale, or an updated residual and its norm.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct RowRegion {
    /// The number of external inputs, which are locals `0..n_inputs`.
    pub n_inputs: usize,
    /// the reduction axis (the last axis of the row shape); reductions keep it as size 1.
    pub axis: usize,
    /// The steps in execution order; step `j` defines local `n_inputs + j`.
    pub steps: Vec<RowStep>,
    /// The local that is the region's result, the equation's value.
    pub output: LocalId,
    /// The other locals the region writes, in order: side output `k` is the value of the
    /// [`OpKind::SideOutput`] `{ index: k }` equation that reads this region's result.
    pub side_outputs: Vec<LocalId>,
}

impl RowRegion {
    /// The type of every local over the input types `ins`: the inputs, then each step's result.
    #[deny(clippy::expect_used, clippy::panic, clippy::unwrap_used)]
    pub fn local_types(&self, ins: &[TensorType]) -> Result<Vec<TensorType>, ShapeError> {
        if ins.len() != self.n_inputs {
            return Err(ShapeError::Arity {
                expected: self.n_inputs,
                got: ins.len(),
            });
        }
        let mut locals: Vec<TensorType> = ins.to_vec();
        let ty_of = |o: &FusedOperand, locals: &[TensorType]| match o {
            FusedOperand::Local(id) => local_ty(locals, *id).cloned(),
            FusedOperand::Lit(s) => Ok(s.ty()),
            FusedOperand::PackLane { .. } => Err(ShapeError::FusedOperand(
                FusedOperandReason::PackLaneInRowRegion,
            )),
        };
        for step in &self.steps {
            let ty = match step {
                RowStep::Pointwise { op, inputs } => {
                    let in_tys = inputs.iter().map(|o| ty_of(o, &locals)).collect::<Result<
                        Vec<TensorType>,
                        ShapeError,
                    >>(
                    )?;
                    let is_literal =
                        |index: usize| matches!(inputs.get(index), Some(FusedOperand::Lit(_)));
                    op.kind().infer(Operands::new(&in_tys, &is_literal))?
                }
                RowStep::Reduce { op, input } => OpKind::Reduce {
                    op: *op,
                    axis: self.axis,
                    keepdim: true,
                }
                .infer(&[ty_of(input, &locals)?])?,
                RowStep::Reshape { input, shape } => OpKind::Reshape {
                    shape: shape.clone(),
                }
                .infer(&[local_ty(&locals, *input)?.clone()])?,
                RowStep::Rope {
                    input,
                    cos,
                    sin,
                    rot,
                } => OpKind::Rope { rot: *rot }.infer(&[
                    local_ty(&locals, *input)?.clone(),
                    local_ty(&locals, *cos)?.clone(),
                    local_ty(&locals, *sin)?.clone(),
                ])?,
                RowStep::WriteSlice {
                    base,
                    update,
                    index,
                    axis,
                } => OpKind::DynamicUpdateSlice { axis: *axis }.infer(&[
                    local_ty(&locals, *base)?.clone(),
                    local_ty(&locals, *update)?.clone(),
                    ty_of(index, &locals)?,
                ])?,
                RowStep::ScatterRows { base, src, slots } => OpKind::ScatterUpdate.infer(&[
                    local_ty(&locals, *base)?.clone(),
                    local_ty(&locals, *src)?.clone(),
                    local_ty(&locals, *slots)?.clone(),
                ])?,
            };
            locals.push(ty);
        }
        Ok(locals)
    }

    /// Whether this row region carries any post-projection reshape, rotary embedding, or in-place
    /// state-write sink step.
    pub fn has_post_ops(&self) -> bool {
        self.steps.iter().any(|step| {
            matches!(
                step,
                RowStep::Reshape { .. }
                    | RowStep::Rope { .. }
                    | RowStep::WriteSlice { .. }
                    | RowStep::ScatterRows { .. }
            )
        })
    }

    /// The external `base` state input donated to `local` when `local` is defined by an in-place
    /// [`RowStep::WriteSlice`] or [`RowStep::ScatterRows`] step; `None` otherwise.
    pub fn sink_base(&self, local: LocalId) -> Option<LocalId> {
        let step = self.steps.get(local.index().checked_sub(self.n_inputs)?)?;
        match step {
            RowStep::WriteSlice { base, .. } | RowStep::ScatterRows { base, .. } => Some(*base),
            RowStep::Pointwise { .. }
            | RowStep::Reduce { .. }
            | RowStep::Reshape { .. }
            | RowStep::Rope { .. } => None,
        }
    }

    /// The external `base` state input donated to the region's primary output, if any.
    pub fn output_sink_base(&self) -> Option<LocalId> {
        self.sink_base(self.output)
    }

    /// The external `base` state input donated to side output `index`, if any.
    pub fn side_output_sink_base(&self, index: usize) -> Option<LocalId> {
        self.side_outputs
            .get(index)
            .and_then(|&local| self.sink_base(local))
    }

    /// The shape of the region's rows over the input types `ins`: what its first reduction reads, the full
    /// width `N` on the last axis whatever the shape of the outputs. `None` for a region with no reduction.
    #[deny(clippy::expect_used, clippy::panic, clippy::unwrap_used)]
    pub fn row_shape(&self, ins: &[TensorType]) -> Result<Option<Vec<usize>>, ShapeError> {
        let locals = self.local_types(ins)?;
        for step in &self.steps {
            if let RowStep::Reduce { input, .. } = step {
                return Ok(match input {
                    FusedOperand::Local(id) => Some(local_ty(&locals, *id)?.shape.clone()),
                    FusedOperand::Lit(_) | FusedOperand::PackLane { .. } => None,
                });
            }
        }
        Ok(None)
    }

    /// The type of each side output over the input types `ins`, in order.
    #[deny(clippy::expect_used, clippy::panic, clippy::unwrap_used)]
    pub fn side_output_types(&self, ins: &[TensorType]) -> Result<Vec<TensorType>, ShapeError> {
        let locals = self.local_types(ins)?;
        self.side_outputs
            .iter()
            .map(|id| local_ty(&locals, *id).cloned())
            .collect()
    }

    /// Whether a [`FusedOp::Cast`] step reads external input `input`: the input a lowering widens as it reads it.
    pub fn widens_input(&self, input: LocalId) -> bool {
        self.steps.iter().any(|step| {
            matches!(
                step,
                RowStep::Pointwise { op: FusedOp::Cast { .. }, inputs }
                    if matches!(inputs.as_slice(), [FusedOperand::Local(local)] if *local == input)
            )
        })
    }

    /// The two-byte float the region's result is narrowed to by its last step, as [`FusedRegion::narrowed_output`].
    pub fn narrowed_output(&self) -> Option<DType> {
        let RowStep::Pointwise { op, .. } = self.steps.last()? else {
            return None;
        };
        if self.output.index() != self.n_inputs + self.steps.len() - 1 {
            return None;
        }
        narrowing_cast(*op)
    }

    /// This region with its result narrowed to `to` by a final `Cast` step, as [`FusedRegion::narrowing_output`].
    pub fn narrowing_output(mut self, to: DType) -> Self {
        self.steps.push(RowStep::Pointwise {
            op: FusedOp::Cast { to },
            inputs: vec![FusedOperand::Local(self.output)],
        });
        self.output = LocalId::new(self.n_inputs + self.steps.len() - 1);
        self
    }

    /// The output type, threading input types through the steps (the un-fused chain's inference). Every side
    /// output must name a local too.
    #[deny(clippy::expect_used, clippy::panic, clippy::unwrap_used)]
    pub fn infer(&self, ins: &[TensorType]) -> Result<TensorType, ShapeError> {
        let locals = self.local_types(ins)?;
        for side in &self.side_outputs {
            local_ty(&locals, *side)?;
        }
        Ok(local_ty(&locals, self.output)?.clone())
    }
}
