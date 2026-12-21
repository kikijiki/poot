//! The contraction epilogue: a pointwise region applied in registers to the head's result before the one
//! store, so a bias, a residual add or an activation costs no dispatch and no round trip through memory.
//!
//! The region is the kernelgen mirror of `poot_graph_ir`'s `ContractionEpilogue` region. Its local 0 is the
//! head's result **after the head's declared rounding**: a narrow head (BF16, F16) narrows the f32
//! accumulator and widens it again before the first step reads it, which is what the unfused program does by
//! storing the head in its own dtype. Every step then rounds through the same dtype, so a multi-step narrow
//! chain keeps each intermediate rounding the unfused kernels would have stored. A final store cannot stand in
//! for a removed rounding.
//!
//! The steps are plain float operations, like fused pointwise regions: a backend compiler may contract a
//! multiply feeding an add into one fused multiply-add, so fused epilogue parity is checked under tier 2
//! float tolerance (ADR-0101) rather than bit-exact no-contraction semantics.

use poot_kernel_ir::{Constant, Local, LocalDecl, Operand, Rvalue, Ty};
use poot_target::{BufferStorage, FragmentDtype, RoundingConversions};

use crate::KernelGenError;
use crate::emit::{Emit, copy};
use crate::fused::{
    FloatOp, FusedScalarOp, LeafView, OffsetLocals, OutputSpace, emit_leaf_offset, emit_scalar_op,
    is_commutative_float_binop, narrow_store,
};
use crate::helpers::{
    Layout, WeightLane, elem, ld, row_major_strides, slice_dtype, view_eff_strides,
};

/// An epilogue with the buffers its leaves read: what a body applies to each output's f32 sum before its store.
/// The bodies that take one store f32, so the epilogue's dtype is f32 too.
#[derive(Clone, Copy)]
pub(crate) struct BoundEpilogue<'a> {
    pub(crate) epilogue: &'a Epilogue,
    pub(crate) leaves: &'a [Local],
    /// How each leaf buffer reads back as a value ([`Epilogue::lanes`]).
    pub(crate) lanes: &'a [Option<WeightLane>],
}

impl BoundEpilogue<'_> {
    /// The value to store for output element `out_index` whose sum is `acc` ([`emit_epilogue`]), a `Narrow` step
    /// rounded as `conversions` says.
    pub(crate) fn emit(
        self,
        e: &mut Emit,
        conversions: RoundingConversions,
        out_index: Local,
        acc: Local,
    ) -> Local {
        emit_epilogue(
            e,
            self.epilogue,
            conversions,
            out_index,
            self.leaves,
            self.lanes,
            acc,
        )
    }
}

/// An operand of an epilogue step.
#[derive(Clone, Copy, Debug)]
pub enum EpilogueInput {
    /// Sibling 0's result (or a single head's result), after the head's rounding.
    Head,
    /// Sibling `s`'s result (`0..siblings`), after the head's rounding, in a combined sibling epilogue.
    Sibling(usize),
    /// Extra input `j` (the request's `leaves`), read at the output element's broadcast position.
    Leaf(usize),
    /// An earlier step's result.
    Step(usize),
    /// An inline literal.
    Lit(f32),
}

/// An epilogue's identity hashes its `f32` literal by bit pattern, so `-0.0` and every NaN payload are different
/// literals.
impl std::hash::Hash for EpilogueInput {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        std::mem::discriminant(self).hash(state);
        match self {
            Self::Head => {}
            Self::Sibling(sibling) => sibling.hash(state),
            Self::Leaf(leaf) => leaf.hash(state),
            Self::Step(step) => step.hash(state),
            Self::Lit(value) => value.to_bits().hash(state),
        }
    }
}

/// One pointwise step: `step[s] = op(inputs...)`, rounded through the epilogue's dtype.
#[derive(Clone, Debug, Hash)]
pub struct EpilogueStep {
    /// The pointwise operation the step computes.
    pub op: FloatOp,
    /// The operation's operands, in the operation's own argument order.
    pub inputs: Vec<EpilogueInput>,
}

/// An extra input of an epilogue: its shape, broadcast against the head's output shape on the right as the graph's
/// pointwise ops do, and how its elements sit in its buffer.
#[derive(Clone, Debug, Hash)]
pub struct EpilogueLeaf {
    /// The leaf's shape, right-aligned against the head's output shape (missing leading axes broadcast).
    pub shape: Vec<usize>,
    /// `None` reads the leaf as the epilogue's `dt` elements; `Some(storage)` reads a narrow packed leaf and
    /// widens it to f32, which needs an f32 epilogue.
    pub storage: Option<BufferStorage>,
}

/// The epilogue of a contraction request: part of the kernel's identity, so two epilogues that differ in any
/// step, literal or leaf shape are different kernels.
///
/// `dt` is the head's dtype and the dtype of every step and the result, and of every leaf read as stored: a
/// narrow head with a wider bias is two dtypes `Binary` already refuses, so a region has exactly one. A narrow
/// weight a [`FusedScalarOp::Widen`](crate::FusedScalarOp::Widen) step widens (a bias stored BF16 under an f32 epilogue) is the exception: its
/// [`EpilogueLeaf::storage`] names the packed lane it is read through. `out_shape` is the head's output shape,
/// which the region runs over; `leaves[j]` is extra input `j`.
#[derive(Clone, Debug, Hash)]
pub struct Epilogue {
    /// The dtype of the head, every step, the result and every leaf read as stored.
    pub dt: Ty,
    /// The head's output shape, which the region runs over.
    pub out_shape: Vec<usize>,
    /// The extra inputs, indexed by [`EpilogueInput::Leaf`].
    pub leaves: Vec<EpilogueLeaf>,
    /// The pointwise steps in evaluation order; a step may name only earlier steps.
    pub steps: Vec<EpilogueStep>,
    /// Which operand is the region's result.
    pub output: EpilogueInput,
}

impl Epilogue {
    /// Refuses an epilogue whose dtype is not f32, for a generator whose output is f32 (the dense `[N, K]`
    /// bodies): their head result is f32 and has no narrow store to round through.
    pub(crate) fn require_f32(&self, generator: &'static str) -> Result<(), KernelGenError> {
        if self.dt == Ty::F32 {
            Ok(())
        } else {
            Err(KernelGenError::Unsupported {
                request: generator,
                reason: "an epilogue over an f32 head must itself be f32",
            })
        }
    }

    /// The fragment dtype the output is stored in (POOT-1448): that of a [`FusedScalarOp::Narrow`](crate::FusedScalarOp::Narrow) output step,
    /// `None` for an output stored as `dt`.
    pub(crate) fn store(&self) -> Option<FragmentDtype> {
        match self.output {
            EpilogueInput::Step(step) => narrow_store(self.steps[step].op.get()),
            EpilogueInput::Head
            | EpilogueInput::Sibling(_)
            | EpilogueInput::Leaf(_)
            | EpilogueInput::Lit(_) => None,
        }
    }

    /// Refuses an epilogue that references a sibling index outside `0..siblings`.
    pub(crate) fn check_siblings(
        &self,
        siblings: usize,
        generator: &'static str,
    ) -> Result<(), KernelGenError> {
        let valid = |input: EpilogueInput| match input {
            EpilogueInput::Head => siblings >= 1,
            EpilogueInput::Sibling(s) => s < siblings,
            EpilogueInput::Leaf(_) | EpilogueInput::Step(_) | EpilogueInput::Lit(_) => true,
        };
        let all_valid = valid(self.output)
            && self
                .steps
                .iter()
                .flat_map(|step| step.inputs.iter().copied())
                .all(valid);
        if all_valid {
            Ok(())
        } else {
            Err(KernelGenError::Unsupported {
                request: generator,
                reason: "epilogue references a sibling accumulator past the contraction's sibling count",
            })
        }
    }

    /// Refuses an epilogue whose output is stored narrow, for a generator whose output buffer is f32 (every body
    /// but the dense register-tiled one).
    pub(crate) fn refuse_narrow_store(
        &self,
        generator: &'static str,
    ) -> Result<(), KernelGenError> {
        match self.store() {
            None => Ok(()),
            Some(_) => Err(KernelGenError::Unsupported {
                request: generator,
                reason: "this body stores an f32 output; only the dense tiled body stores a narrowed one",
            }),
        }
    }

    /// The number of extra buffers the kernel takes between its contraction operands and its output.
    pub(crate) fn leaf_count(&self) -> usize {
        self.leaves.len()
    }

    /// The lane each leaf is read through: `None` for a leaf read as `dt` elements.
    pub(crate) fn lanes(
        &self,
        generator: &'static str,
    ) -> Result<Vec<Option<WeightLane>>, KernelGenError> {
        self.leaves
            .iter()
            .map(|leaf| match leaf.storage {
                None => Ok(None),
                Some(_) if self.dt != Ty::F32 => Err(KernelGenError::Unsupported {
                    request: generator,
                    reason: "a widened epilogue leaf needs an f32 epilogue",
                }),
                Some(storage) => WeightLane::of(generator, storage).map(Some),
            })
            .collect()
    }

    /// The parameter declaration of the leaf buffer read through `lane`.
    pub(crate) fn leaf_param(&self, lane: Option<WeightLane>) -> LocalDecl {
        match lane {
            None => ld(slice_dtype(self.dt.clone(), false), false),
            Some(lane) => lane.param(),
        }
    }
}

/// `value` rounded through `dt` and widened back to f32: the register image of storing it in `dt` and
/// reading it again. A no-op for f32.
fn round_through(e: &mut Emit, dt: &Ty, value: Local) -> Local {
    if !matches!(dt, Ty::BF16 | Ty::F16) {
        return value;
    }
    let narrow = e.let_(
        dt.clone(),
        Rvalue::Cast {
            to: dt.clone(),
            operand: copy(value),
        },
    );
    e.let_(
        Ty::F32,
        Rvalue::Cast {
            to: Ty::F32,
            operand: copy(narrow),
        },
    )
}

/// Emit `epilogue` over the head result `acc` (an f32 accumulator) of output element `out_index`, reading
/// leaf `j` from buffer `leaves[j]`; the value to store, widened to f32 (the caller narrows it to the
/// output dtype on store).
pub(crate) fn emit_epilogue(
    e: &mut Emit,
    epilogue: &Epilogue,
    conversions: RoundingConversions,
    out_index: Local,
    leaves: &[Local],
    lanes: &[Option<WeightLane>],
    acc: Local,
) -> Local {
    emit_combined_epilogue(e, epilogue, conversions, out_index, leaves, lanes, &[acc])
}

/// Emit `epilogue` over one or more sibling f32 accumulators `accs` (`Head` / `Sibling(0)` -> `accs[0]`,
/// `Sibling(s)` -> `accs[s]`) of output element `out_index`, reading leaf `j` from buffer `leaves[j]`.
pub(crate) fn emit_combined_epilogue(
    e: &mut Emit,
    epilogue: &Epilogue,
    conversions: RoundingConversions,
    out_index: Local,
    leaves: &[Local],
    lanes: &[Option<WeightLane>],
    accs: &[Local],
) -> Local {
    debug_assert_eq!(leaves.len(), epilogue.leaves.len());
    debug_assert_eq!(lanes.len(), epilogue.leaves.len());
    let heads: Vec<Local> = accs
        .iter()
        .map(|&acc| round_through(e, &epilogue.dt, acc))
        .collect();
    let out_shape = epilogue.out_shape.as_slice();
    let out_strides = row_major_strides(out_shape);
    let mut leaf_values: Vec<Option<Local>> = vec![None; leaves.len()];
    let mut steps: Vec<Local> = Vec::with_capacity(epilogue.steps.len());
    for step in &epilogue.steps {
        let mut step_inputs: std::borrow::Cow<'_, [EpilogueInput]> =
            std::borrow::Cow::Borrowed(&step.inputs);
        if let FusedScalarOp::Binary(b) = step.op.get()
            && is_commutative_float_binop(b)
            && step.inputs.len() == 2
        {
            let key = |inp: EpilogueInput| match inp {
                EpilogueInput::Head => (0u8, 0usize, 0u32),
                EpilogueInput::Sibling(s) => (1, s, 0),
                EpilogueInput::Leaf(j) => (2, j, 0),
                EpilogueInput::Step(s) => (3, s, 0),
                EpilogueInput::Lit(v) => (4, 0, v.to_bits()),
            };
            if key(step.inputs[0]) > key(step.inputs[1]) {
                step_inputs = std::borrow::Cow::Owned(vec![step.inputs[1], step.inputs[0]]);
            }
        }
        let mut operands = Vec::with_capacity(step_inputs.len());
        for input in step_inputs.iter() {
            operands.push(match *input {
                EpilogueInput::Head => copy(heads[0]),
                EpilogueInput::Sibling(s) => copy(heads[s]),
                EpilogueInput::Step(s) => copy(steps[s]),
                EpilogueInput::Lit(value) => Operand::Const(Constant::F32(value)),
                EpilogueInput::Leaf(j) => {
                    let value = *leaf_values[j].get_or_insert_with(|| {
                        read_leaf(
                            e,
                            epilogue,
                            conversions,
                            LeafRead {
                                index: j,
                                lane: lanes[j],
                                buffer: leaves[j],
                            },
                            OutputElement {
                                strides: &out_strides,
                                index: out_index,
                            },
                        )
                    });
                    copy(value)
                }
            });
        }
        let result = {
            let (al, stmts) = e.parts();
            let result = al.add(Ty::F32, false);
            emit_scalar_op(result, step.op, &operands, conversions, al, stmts);
            result
        };
        steps.push(round_through(e, &epilogue.dt, result));
    }
    match epilogue.output {
        EpilogueInput::Head => heads[0],
        EpilogueInput::Sibling(s) => heads[s],
        EpilogueInput::Step(s) => steps[s],
        EpilogueInput::Leaf(j) => *leaf_values[j].get_or_insert_with(|| {
            read_leaf(
                e,
                epilogue,
                conversions,
                LeafRead {
                    index: j,
                    lane: lanes[j],
                    buffer: leaves[j],
                },
                OutputElement {
                    strides: &out_strides,
                    index: out_index,
                },
            )
        }),
        EpilogueInput::Lit(value) => {
            e.let_(Ty::F32, Rvalue::Use(Operand::Const(Constant::F32(value))))
        }
    }
}

/// One epilogue leaf to read: which leaf, the lane it is read through when it is packed, and its buffer.
#[derive(Clone, Copy)]
struct LeafRead {
    index: usize,
    lane: Option<WeightLane>,
    buffer: Local,
}

/// The output element a leaf broadcasts to: its flat index and the output strides that split it.
#[derive(Clone, Copy)]
struct OutputElement<'a> {
    strides: &'a [usize],
    index: Local,
}

/// Leaf `leaf` of `epilogue` (a half decoded as `conversions` says) at the broadcast position of output element
/// `at`, widened to f32.
fn read_leaf(
    e: &mut Emit,
    epilogue: &Epilogue,
    conversions: RoundingConversions,
    leaf: LeafRead,
    at: OutputElement<'_>,
) -> Local {
    let LeafRead {
        index: j,
        lane,
        buffer,
    } = leaf;
    let OutputElement {
        strides: out_strides,
        index: out_index,
    } = at;
    let (dt, shape, out_shape) = (&epilogue.dt, &epilogue.leaves[j].shape, &epilogue.out_shape);
    let (eff, base) = view_eff_strides(out_shape, shape, &Layout::contiguous(shape));
    let offset = {
        let (al, stmts) = e.parts();
        let offset = al.add(Ty::Usize, true);
        emit_leaf_offset(
            LeafView { eff: &eff, base },
            OutputSpace {
                strides: out_strides,
                shape: out_shape,
            },
            OffsetLocals {
                index: out_index,
                offset,
            },
            al,
            stmts,
        );
        offset
    };
    if let Some(lane) = lane {
        return lane.emit_elem(e, conversions, buffer, offset);
    }
    let raw = e.let_(dt.clone(), Rvalue::Use(Operand::Copy(elem(buffer, offset))));
    if matches!(dt, Ty::BF16 | Ty::F16) {
        e.let_(
            Ty::F32,
            Rvalue::Cast {
                to: Ty::F32,
                operand: copy(raw),
            },
        )
    } else {
        raw
    }
}
