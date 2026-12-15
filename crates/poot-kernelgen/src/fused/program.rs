//! The fused programs a request describes: leaves, steps and row reductions.

use super::{
    BinOp, BodySize, BufferStorage, FragmentDtype, FusedScalarOp, RoundingConversions, RowKind, Ty,
    is_cmp, narrow_store,
};

macro_rules! index_id {
    ($(#[$meta:meta])* $name:ident) => {
        $(#[$meta])*
        #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub struct $name(usize);

        impl $name {
            /// The id at `index` of its own index space.
            pub const fn new(index: usize) -> Self {
                Self(index)
            }

            /// The position this id names in its own index space.
            pub const fn index(self) -> usize {
                self.0
            }
        }

        impl std::fmt::Debug for $name {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, "{}{}", stringify!($name), self.0)
            }
        }

        impl std::fmt::Display for $name {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, "{}", self.0)
            }
        }
    };
}

index_id! {
    /// An input leaf of a fused kernel: its position among the kernel's input slices (`leaf_tys`, `leaf_storage`).
    /// Distinct from a [`StepId`] (a prior step's register) and a [`LaneId`] (a word of a packed leaf): each is a
    /// `usize` elsewhere, and none can stand for another.
    ///
    /// ```compile_fail,E0308
    /// use poot_kernelgen::FusedInput;
    ///
    /// let _ = FusedInput::Leaf(0usize);
    /// ```
    LeafId
}

index_id! {
    /// A step of a fused kernel: its position in `steps`, whose result sits in one register.
    StepId
}

index_id! {
    /// A lane of a packed I32 leaf: a coordinate along the leaf's last axis.
    LaneId
}

/// An operand of a fused step: a leaf input (read with broadcast strides), a prior step's register, or an
/// inline literal.
#[derive(Clone, Copy, Debug)]
pub enum FusedInput {
    /// A leaf input, read at the output element's broadcast position.
    Leaf(LeafId),
    /// The register of an earlier step.
    Step(StepId),
    /// An inline `f32` literal.
    Lit(f32),
    /// An inline `i32` literal, for exact-I32 regions.
    LitI32(i32),
    /// Last-axis lane of a packed I32 leaf. The leaf's last dimension is the pack width.
    LeafLane {
        /// The packed I32 leaf.
        leaf: LeafId,
        /// Which last-axis lane of that leaf's word to read.
        lane: LaneId,
    },
}

/// One step of a fused region: `step[s] = op(inputs...)`, computed in a register.
#[derive(Clone, Debug, Hash)]
pub struct ScalarStep {
    /// The scalar operation the step computes.
    pub op: FusedScalarOp,
    /// The operation's operands, in the operation's own argument order.
    pub inputs: Vec<FusedInput>,
}

/// The element type a fused kernel reads one leaf as.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LeafTy {
    /// A 32-bit float leaf.
    F32,
    /// A 32-bit integer leaf (a `Select` condition in a float region, any operand in an exact-I32 region).
    I32,
    /// A two-byte float leaf, read as stored. A `Select` step moves it; any other step reads it widened to
    /// F32 and rounds its result back to this type (every value operand of such a step has this one type).
    BF16,
    /// A two-byte float leaf in IEEE half format, read as stored (see [`LeafTy::BF16`]).
    F16,
}

impl LeafTy {
    pub(super) fn ty(self) -> Ty {
        match self {
            Self::F32 => Ty::F32,
            Self::I32 => Ty::I32,
            Self::BF16 => Ty::BF16,
            Self::F16 => Ty::F16,
        }
    }
}

/// The recipe for a fused elementwise kernel: one input slice per entry of `leaf_tys`, a straight-line list of scalar
/// steps, and which value is written out. The kernelgen-native mirror of `poot_graph_ir::FusedRegion`
/// (kept separate so kernelgen does not depend on the graph IR).
#[derive(Clone, Debug, Hash)]
pub struct FusedKernel {
    /// The element type of each leaf, one per leaf. A float region reads F32 leaves, plus I32 leaves that
    /// only a `Select` step may read (its condition); an exact-I32 region reads I32 leaves only.
    pub leaf_tys: Vec<LeafTy>,
    /// The scalar steps in evaluation order; a step may name only earlier steps.
    pub steps: Vec<ScalarStep>,
    /// The value written out, as a leaf, a step or a literal.
    pub output: FusedInput,
}

/// A last-axis reduction op inside a row-wise fused region.
#[derive(Clone, Copy, Debug, Hash)]
pub enum RowReduce {
    /// Sum of the row.
    Sum,
    /// Maximum of the row.
    Max,
}

/// One step of a row-wise fused region: a pointwise op (a Map over the row when any operand is a row
/// value, a per-row Scalar op otherwise) or a last-axis reduction (a row value -> a per-row scalar).
#[derive(Clone, Debug, Hash)]
pub enum RowOp {
    /// A pointwise op over row values and per-row scalars.
    Pointwise {
        /// The scalar operation the step computes.
        op: FusedScalarOp,
        /// The operation's operands; a [`FusedInput::Leaf`] is a row value, a [`FusedInput::Step`] a row value or a per-row scalar.
        inputs: Vec<FusedInput>,
    },
    /// A last-axis reduction of a row value to a per-row scalar.
    Reduce {
        /// The reduction operator.
        op: RowReduce,
        /// The row value reduced.
        input: FusedInput,
    },
    /// A per-row scalar read of a leaf whose last axis is broadcast (`col_stride == 0`), widened through the
    /// leaf's [`RowKernel::leaf_storage`] lane once per row (e.g. a contraction epilogue bias or residual read
    /// after Split-K partial reduction).
    ScalarLeaf {
        /// The broadcast leaf to read once per row.
        leaf: LeafId,
    },
}

/// A request's identity hashes its `f32` literal by bit pattern, so `-0.0` and every NaN payload are different
/// literals.
impl std::hash::Hash for FusedInput {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        std::mem::discriminant(self).hash(state);
        match self {
            Self::Leaf(leaf) => leaf.hash(state),
            Self::Step(step) => step.hash(state),
            Self::Lit(value) => value.to_bits().hash(state),
            Self::LitI32(value) => value.hash(state),
            Self::LeafLane { leaf, lane } => {
                leaf.hash(state);
                lane.hash(state);
            }
        }
    }
}

/// A value of a row-wise fused kernel that can be written out: a leaf row or a step's result, never a literal
/// or a packed lane.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum RowValue {
    /// An input leaf's row.
    Leaf(LeafId),
    /// A step's result.
    Step(StepId),
}

impl From<RowValue> for FusedInput {
    fn from(value: RowValue) -> Self {
        match value {
            RowValue::Leaf(leaf) => Self::Leaf(leaf),
            RowValue::Step(step) => Self::Step(step),
        }
    }
}

/// The recipe for a row-wise (reduction-rooted) fused kernel: `n_leaves` input slices, `n_cols` = the
/// reduction extent N, a straight-line list of steps, and which value is written out (a row value). The
/// kernelgen-native mirror of `poot_graph_ir::RowRegion`. Lowered by [`fused_row`] to one kernel that
/// processes a row per thread, computing each reduction into a register and recomputing the pointwise
/// chain per pass.
#[derive(Clone, Debug, Hash)]
pub struct RowKernel {
    /// Number of input leaves, each a row-major tensor whose last axis is the reduction extent.
    pub n_leaves: usize,
    /// How each leaf's elements sit in its buffer, one per leaf: f32 for a leaf read as stored, packed
    /// BF16 or F16 for a narrow leaf a [`FusedScalarOp::Widen`] step widens in registers.
    pub leaf_storage: Vec<BufferStorage>,
    /// The reduction extent `N`: the last-axis length of every leaf.
    pub n_cols: usize,
    /// The steps in evaluation order; a step may name only earlier steps.
    pub steps: Vec<RowOp>,
    /// The value written out last, the equation's result.
    pub output: RowValue,
    /// The other values written out (POOT-1456), each to its own parameter before `output`'s. A row value is
    /// written per element like the output; a per-row scalar (a reduction, or a step over reductions only) once
    /// per row, by lane 0, at the row's index.
    pub side_outputs: Vec<RowValue>,
}

impl RowKernel {
    /// The position of `value` in the recipe's one value space: the leaves, then the steps.
    pub(super) fn slot(&self, value: RowValue) -> usize {
        match value {
            RowValue::Leaf(leaf) => leaf.index(),
            RowValue::Step(step) => self.n_leaves + step.index(),
        }
    }

    /// The values written out, in parameter order: the side outputs, then the output.
    pub(crate) fn writes(&self) -> impl Iterator<Item = RowValue> + '_ {
        self.side_outputs
            .iter()
            .copied()
            .chain(std::iter::once(self.output))
    }

    /// The fragment dtype `value` is stored in: that of a [`FusedScalarOp::Narrow`] step, `None` for an f32 value.
    pub(crate) fn store_of(&self, value: RowValue) -> Option<FragmentDtype> {
        match value {
            RowValue::Step(step) => match &self.steps[step.index()] {
                RowOp::Pointwise { op, .. } => narrow_store(*op),
                RowOp::Reduce { .. } | RowOp::ScalarLeaf { .. } => None,
            },
            RowValue::Leaf(_) => None,
        }
    }

    /// Whether each value of the recipe's value space (the leaves, then the steps) is a row (one per element) or
    /// a per-row scalar: a reduction, or a pointwise step over per-row scalars and literals only.
    pub(super) fn kinds(&self) -> Vec<RowKind> {
        let n = self.n_leaves;
        let mut kind = vec![RowKind::Row; n + self.steps.len()];
        for (s, step) in self.steps.iter().enumerate() {
            kind[n + s] = match step {
                RowOp::Reduce { .. } | RowOp::ScalarLeaf { .. } => RowKind::Scalar,
                RowOp::Pointwise { inputs, .. } => {
                    let any_row = inputs.iter().any(|i| match i {
                        FusedInput::Leaf(_) => true,
                        FusedInput::Step(st) => {
                            kind.get(n + st.index()).copied() == Some(RowKind::Row)
                        }
                        FusedInput::Lit(_)
                        | FusedInput::LitI32(_)
                        | FusedInput::LeafLane { .. } => false,
                    });
                    if any_row {
                        RowKind::Row
                    } else {
                        RowKind::Scalar
                    }
                }
            };
        }
        kind
    }

    /// Whether `value` is a per-row scalar, written once per row rather than per element.
    pub(crate) fn writes_per_row_scalar(&self, value: RowValue) -> bool {
        self.kinds().get(self.slot(value)).copied() == Some(RowKind::Scalar)
    }
}

impl FusedKernel {
    /// The number of input leaves.
    pub fn n_leaves(&self) -> usize {
        self.leaf_tys.len()
    }

    /// The region of one step, `op` over `inputs`, whose result is the output: what every unary, binary and
    /// scalar-literal equation lowers to. `leaf_tys` types the leaves the inputs name.
    pub fn one_step(op: FusedScalarOp, leaf_tys: Vec<LeafTy>, inputs: Vec<FusedInput>) -> Self {
        Self {
            leaf_tys,
            steps: vec![ScalarStep { op, inputs }],
            output: FusedInput::Step(StepId::new(0)),
        }
    }
}

impl FusedScalarOp {
    /// An upper bound of what one step of this op adds to a body, over the f32 and the I32 emitters: its
    /// statements and the fresh temporaries it allocates, not counting the step's own result register.
    fn size(self) -> BodySize {
        let (instructions, locals) = match self {
            Self::Unary(_) | Self::Math(_) | Self::Recip | Self::Widen | Self::I32ToF32 => (1, 0),
            Self::Binary(BinOp::Shl) => (2, 1),
            Self::Binary(BinOp::Shr) => (5, 4),
            Self::Binary(op) if is_cmp(op) => (2, 1),
            Self::Binary(_) => (1, 0),
            Self::Tanh => (11, 10),
            Self::Erf => (24, 23),
            Self::Select => (2, 1),
            Self::GeU | Self::RemU => (4, 3),
            // The operand's copy, the rounding's own statements and the copy of its result; the store's narrowing
            // is one more, which a narrowed output step is the only one to need. The integer form is the larger
            // rounding (POOT-1458), so it bounds every device's.
            Self::Narrow(dtype) => {
                let rounding =
                    crate::precision::rounding_statements(RoundingConversions::NONE, dtype);
                (rounding + 3, rounding + 2)
            }
        };
        BodySize {
            instructions,
            locals,
        }
    }

    /// [`Self::size`] plus the step's result register.
    pub(super) fn step_size(self) -> BodySize {
        self.size().plus(BodySize {
            instructions: 0,
            locals: 1,
        })
    }
}
