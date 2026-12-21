//! The pointwise fused synthesizers.

use super::{
    Alloc, BasicBlock, BinOp, BlockId, Body, Constant, FloatOp, FusedInput, FusedKernel,
    FusedScalarOp, HashMap, IndexAxis, KernelGenError, LaneId, Layout, LeafId, LeafTy, Local,
    OffsetScratch, Operand, Place, RoundingConversions, Rvalue, Statement, Terminator, Ty, UnOp,
    canonical_binary_operands, copy, elem, emit_scalar_op, emit_scalar_op_i32, emit_view_offset,
    fragment_ty, guard, is_commutative_float_binop, ld, local, row_major_strides, slice_dtype,
    view_eff_strides,
};
use crate::data_movement::{Vec4ReadMode, layout_vec4_mode};
use crate::request::ViewOperand;

/// The element types of a float region: each step's result type and the output's.
pub(super) struct FloatRegionTys {
    steps: Vec<Ty>,
    output: Ty,
}

/// Type a region the float synthesizer lowers and refuse what no body can state. A step computes in F32,
/// except that a step over I32 words is an I32 step: exact integer arithmetic (a comparison writes I32
/// 0 or 1) that only a `Select` or an `I32ToF32` step turns into a float. So an I32 producer chain and the
/// float chain that consumes it are one region, with the cast between them. An I32 leaf feeds an I32 step,
/// a `Select` condition or a cast; mixing I32 and F32 operands in one arithmetic step has no meaning and is
/// refused. A two-byte float step (every value operand of one type, an F32 literal allowed) computes in F32 on
/// the widened operands and rounds its result to that type; a `Select` moves its branches, which agree in type,
/// and is itself that type. The region output is a float: an I32 result is the exact-I32 synthesizer's.
pub(super) fn check_float_region_tys(
    generator: &'static str,
    k: &FusedKernel,
) -> Result<FloatRegionTys, KernelGenError> {
    let leaf_ty = |leaf: LeafId| k.leaf_tys.get(leaf.index()).copied().map(LeafTy::ty);
    let mut steps: Vec<Ty> = Vec::with_capacity(k.steps.len());
    let input_ty = |input: &FusedInput, steps: &[Ty]| match input {
        FusedInput::Leaf(leaf) => leaf_ty(*leaf).unwrap_or(Ty::F32),
        FusedInput::Step(step) => steps.get(step.index()).cloned().unwrap_or(Ty::F32),
        FusedInput::LitI32(_) => Ty::I32,
        FusedInput::Lit(_) | FusedInput::LeafLane { .. } => Ty::F32,
    };
    let consumer_error = |input: &FusedInput, ty: &Ty, consumer: String| match (input, ty) {
        (FusedInput::Leaf(leaf), Ty::I32) => KernelGenError::IndexLeafOperand {
            generator,
            leaf: *leaf,
            consumer,
        },
        _ => KernelGenError::NarrowOperand {
            generator,
            consumer,
        },
    };
    for (index, step) in k.steps.iter().enumerate() {
        let operand_tys: Vec<Ty> = step
            .inputs
            .iter()
            .map(|input| input_ty(input, &steps))
            .collect();
        let refuse = |position: usize| {
            consumer_error(
                &step.inputs[position],
                &operand_tys[position],
                format!("{:?}", step.op),
            )
        };
        let result = match step.op {
            FusedScalarOp::I32ToF32 => {
                if operand_tys.first() != Some(&Ty::I32) {
                    return Err(KernelGenError::IndexCastOperand {
                        generator,
                        step: index,
                    });
                }
                Ty::F32
            }
            FusedScalarOp::Select => {
                if operand_tys.first() != Some(&Ty::I32) {
                    return Err(refuse(0));
                }
                let branches = operand_tys.get(1..).unwrap_or_default();
                let first = branches.first().cloned();
                if branches.iter().any(|ty| Some(ty) != first.as_ref()) {
                    return Err(KernelGenError::NarrowOperand {
                        generator,
                        consumer: "a Select whose branches differ in type".to_string(),
                    });
                }
                first.unwrap_or(Ty::F32)
            }
            FusedScalarOp::GeU
            | FusedScalarOp::RemU
            | FusedScalarOp::Unary(UnOp::Not)
            | FusedScalarOp::Binary(_)
                if !operand_tys.is_empty() && operand_tys.iter().all(|ty| ty == &Ty::I32) =>
            {
                Ty::I32
            }
            // The rounding of an f32 value to a fragment dtype (POOT-1448): a value of that dtype.
            FusedScalarOp::Narrow(dtype) => {
                if operand_tys.first() != Some(&Ty::F32) {
                    return Err(refuse(0));
                }
                fragment_ty(dtype)
            }
            op => {
                // A float step. Its value operands are all F32, and it computes in F32; or all one two-byte float
                // type `T`, and it computes in F32 on their widened values and rounds back to `T`, as the unfused
                // op does (spec 024). An F32 literal is a constant of either. An I32 operand, or operands of
                // mixed widths, has no float meaning here, and nor has the widening cast of a leaf's lane.
                let narrow = match op {
                    FusedScalarOp::Widen => None,
                    _ => step
                        .inputs
                        .iter()
                        .zip(&operand_tys)
                        .find(|(input, _)| !matches!(input, FusedInput::Lit(_)))
                        .and_then(|(_, ty)| matches!(ty, Ty::BF16 | Ty::F16).then(|| ty.clone())),
                };
                let expected = narrow.clone().unwrap_or(Ty::F32);
                if let Some(position) = step
                    .inputs
                    .iter()
                    .zip(&operand_tys)
                    .position(|(input, ty)| !matches!(input, FusedInput::Lit(_)) && ty != &expected)
                {
                    return Err(refuse(position));
                }
                expected
            }
        };
        steps.push(result);
    }
    let output = input_ty(&k.output, &steps);
    if output == Ty::I32 {
        return Err(consumer_error(
            &k.output,
            &output,
            "the region output".to_string(),
        ));
    }
    Ok(FloatRegionTys { steps, output })
}

/// [`fused`] reading each leaf through its own physical [`Layout`]. Byte-identical to `fused` when every layout
/// is `Layout::contiguous` and `x_groups` is `None`. `Some(xg)` folds the 1-D element index onto a 2-D grid like
/// [`fused_i32_views_grid`], past the target's X grid cap: it must match the launch's `x_groups`
/// (`fold_groups`), and the caller must bake `workgroup_size[0] = ELEMENTWISE_2D_WORKGROUP_SIZE`.
pub(crate) fn fused_views(
    name: &str,
    out_shape: &[usize],
    leaf_shapes: &[&[usize]],
    leaf_layouts: &[Layout],
    k: &FusedKernel,
    x_groups: Option<usize>,
    conversions: RoundingConversions,
) -> Result<Body, KernelGenError> {
    if leaf_shapes.len() != k.n_leaves() {
        return Err(KernelGenError::CountMismatch {
            generator: "fused_views",
            what: "leaf shape count".to_string(),
            expected: k.n_leaves(),
            actual: leaf_shapes.len(),
        });
    }
    if leaf_layouts.len() != k.n_leaves() {
        return Err(KernelGenError::CountMismatch {
            generator: "fused_views",
            what: "leaf layout count".to_string(),
            expected: k.n_leaves(),
            actual: leaf_layouts.len(),
        });
    }
    let region_tys = check_float_region_tys("fused_views", k)?;
    let out_strides = row_major_strides(out_shape);
    let n = k.n_leaves();

    // params: leaves are locals 1..=n (read-only slices), the output is local n+1 (mut slice).
    let mut locals = vec![ld(Ty::Unit, false)];
    for leaf in &k.leaf_tys {
        locals.push(ld(slice_dtype(leaf.ty(), false), false));
    }
    locals.push(ld(slice_dtype(region_tys.output.clone(), true), true));
    let mut al = Alloc::new(locals);
    let out_local = local((n + 1) as u32);

    let i = al.add(Ty::Usize, false);
    let len = al.add(Ty::Usize, false);
    let cmp = al.add(Ty::Bool, false);
    // index-math scratch, reused across leaves.
    let scratch = OffsetScratch::new(&mut al);
    // per-leaf running offset + the read value register.
    let leaf_off: Vec<Local> = (0..n).map(|_| al.add(Ty::Usize, true)).collect();
    let leaf_val: Vec<Local> = k
        .leaf_tys
        .iter()
        .map(|leaf| al.add(leaf.ty(), false))
        .collect();
    // per-step result register.
    let step_reg: Vec<Local> = region_tys
        .steps
        .iter()
        .map(|ty| al.add(ty.clone(), false))
        .collect();

    let mut body: Vec<Statement> = Vec::new();
    // read each leaf at its view-mapped offset (base 0, row-major eff strides, for a plain buffer).
    for (li, lshape) in leaf_shapes.iter().enumerate() {
        let (eff, base) = view_eff_strides(out_shape, lshape, &leaf_layouts[li]);
        let off = leaf_off[li];
        emit_view_offset(&scratch, &out_strides, &eff, base, i, off, &mut body);
        body.push(Statement::Assign(
            Place::local(leaf_val[li]),
            Rvalue::Use(copy(elem(local((li + 1) as u32), off))),
        ));
    }

    // resolve a recipe operand to a register copy or an inline constant.
    let resolve = |inp: &FusedInput| -> Result<Operand, KernelGenError> {
        Ok(match inp {
            FusedInput::Leaf(j) => copy(Place::local(leaf_val[j.index()])),
            FusedInput::Step(s) => copy(Place::local(step_reg[s.index()])),
            FusedInput::Lit(c) => Operand::Const(Constant::F32(*c)),
            FusedInput::LitI32(c) => Operand::Const(Constant::I32(*c)),
            FusedInput::LeafLane { .. } => {
                return Err(KernelGenError::ForeignToRegion {
                    generator: "fused_views",
                    what: format!("the I32 packed lane {inp:?} in a float region"),
                });
            }
        })
    };
    // evaluate the steps in order (each references only earlier leaves/steps); a step over I32 words is
    // emitted by the exact-integer emitter.
    for (s, step) in k.steps.iter().enumerate() {
        let mut operands = step
            .inputs
            .iter()
            .map(&resolve)
            .collect::<Result<Vec<Operand>, _>>()?;
        let step_ty = &region_tys.steps[s];
        if *step_ty == Ty::I32 {
            emit_scalar_op_i32(step_reg[s], step.op, &operands, &mut al, &mut body)?;
        } else if let FusedScalarOp::Narrow(_) = step.op {
            // Rounded once, then held as the two-byte value it is exact in.
            let rounded = al.add(Ty::F32, false);
            emit_scalar_op(
                rounded,
                FloatOp::new(step.op)?,
                &operands,
                conversions,
                &mut al,
                &mut body,
            );
            body.push(Statement::Assign(
                Place::local(step_reg[s]),
                Rvalue::Narrow {
                    to: step_ty.clone(),
                    operand: copy(Place::local(rounded)),
                },
            ));
        } else if matches!(step_ty, Ty::BF16 | Ty::F16) && step.op != FusedScalarOp::Select {
            // A two-byte float step: widen each value operand to F32, compute, round the result to the step's type.
            for (operand, input) in operands.iter_mut().zip(&step.inputs) {
                if matches!(input, FusedInput::Lit(_)) {
                    continue;
                }
                let widened = al.add(Ty::F32, false);
                body.push(Statement::Assign(
                    Place::local(widened),
                    Rvalue::Cast {
                        to: Ty::F32,
                        operand: operand.clone(),
                    },
                ));
                *operand = copy(Place::local(widened));
            }
            let computed = al.add(Ty::F32, false);
            emit_scalar_op(
                computed,
                FloatOp::new(step.op)?,
                &operands,
                conversions,
                &mut al,
                &mut body,
            );
            body.push(Statement::Assign(
                Place::local(step_reg[s]),
                Rvalue::Cast {
                    to: step_ty.clone(),
                    operand: copy(Place::local(computed)),
                },
            ));
        } else {
            emit_scalar_op(
                step_reg[s],
                FloatOp::new(step.op)?,
                &operands,
                conversions,
                &mut al,
                &mut body,
            );
        }
    }
    // out[i] = the region output value.
    body.push(Statement::Assign(
        elem(out_local, i),
        Rvalue::Use(resolve(&k.output)?),
    ));

    let bb1 = BasicBlock {
        statements: vec![
            Statement::Assign(Place::local(len), Rvalue::Len(Place::local(out_local))),
            Statement::Assign(
                Place::local(cmp),
                Rvalue::BinaryOp(BinOp::Lt, copy(Place::local(i)), copy(Place::local(len))),
            ),
        ],
        terminator: guard(cmp, 3, 2),
    };
    let bb2 = BasicBlock {
        statements: body,
        terminator: Terminator::Return,
    };
    let bb3 = BasicBlock {
        statements: vec![],
        terminator: Terminator::Return,
    };
    Ok(pointwise_body(
        name,
        (n + 1) as u32,
        al,
        i,
        PointwiseBlocks {
            check: bb1,
            work: bb2,
            exit: bb3,
        },
        x_groups,
    ))
}

/// Whether `op` lowers cleanly lanewise on `Ty::Vec { elem: Ty::F32, lanes: 4 }` across every GPU
/// backend (SPIR-V, NVPTX, AMDGCN) and the kernel-IR interpreter.
fn is_vec4_f32_op(op: FusedScalarOp) -> bool {
    matches!(
        op,
        FusedScalarOp::Binary(BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div)
            | FusedScalarOp::Unary(UnOp::Neg)
            | FusedScalarOp::Recip
    )
}

/// Whether a float pointwise kernel over `out_shape` and `leaves` has a proven-aligned 4-lane vector
/// lowering (`fused_views_vec4`).
pub(crate) fn pointwise_supports_vec4(
    out_shape: &[usize],
    leaves: &[ViewOperand],
    k: &FusedKernel,
) -> bool {
    if leaves.len() != k.n_leaves() {
        return false;
    }
    let out_numel: usize = out_shape.iter().product();
    if out_numel < 4 || !out_numel.is_multiple_of(4) {
        return false;
    }
    if !k.leaf_tys.iter().all(|&ty| ty == LeafTy::F32) {
        return false;
    }
    let is_f32_input = |inp: &FusedInput| {
        matches!(
            inp,
            FusedInput::Leaf(_) | FusedInput::Step(_) | FusedInput::Lit(_)
        )
    };
    if !is_f32_input(&k.output) {
        return false;
    }
    if !k
        .steps
        .iter()
        .all(|step| is_vec4_f32_op(step.op) && step.inputs.iter().all(is_f32_input))
    {
        return false;
    }
    leaves.iter().all(|leaf| {
        let (eff, base) = view_eff_strides(out_shape, &leaf.shape, &leaf.layout);
        layout_vec4_mode(
            out_shape,
            &Layout {
                strides: eff,
                offset: base,
            },
        )
        .is_some()
    })
}

/// 4-element vectorized float pointwise synthesizer (`PointwiseForm::FloatVec4`): each thread computes
/// 4 contiguous aligned `f32` output elements via 128-bit `VectorLoad`/`VectorStore` (and scalar load +
/// `VectorSplat` for inner-axis broadcast leaves or inline float literals).
pub(crate) fn fused_views_vec4(
    name: &str,
    out_shape: &[usize],
    leaf_shapes: &[&[usize]],
    leaf_layouts: &[Layout],
    k: &FusedKernel,
    x_groups: Option<usize>,
) -> Result<Body, KernelGenError> {
    if leaf_shapes.len() != k.n_leaves() {
        return Err(KernelGenError::CountMismatch {
            generator: "fused_views_vec4",
            what: "leaf shape count".to_string(),
            expected: k.n_leaves(),
            actual: leaf_shapes.len(),
        });
    }
    if leaf_layouts.len() != k.n_leaves() {
        return Err(KernelGenError::CountMismatch {
            generator: "fused_views_vec4",
            what: "leaf layout count".to_string(),
            expected: k.n_leaves(),
            actual: leaf_layouts.len(),
        });
    }
    let out_numel: usize = out_shape.iter().product();
    if out_numel < 4 || !out_numel.is_multiple_of(4) {
        return Err(KernelGenError::Unsupported {
            request: "fused_views_vec4",
            reason: "output element count must be a non-zero multiple of 4",
        });
    }
    if !k.leaf_tys.iter().all(|&ty| ty == LeafTy::F32) {
        return Err(KernelGenError::Unsupported {
            request: "fused_views_vec4",
            reason: "vec4 pointwise requires F32 leaves",
        });
    }
    let mut leaf_modes = Vec::with_capacity(k.n_leaves());
    for (li, lshape) in leaf_shapes.iter().enumerate() {
        let (eff, base) = view_eff_strides(out_shape, lshape, &leaf_layouts[li]);
        let mode = layout_vec4_mode(
            out_shape,
            &Layout {
                strides: eff.clone(),
                offset: base,
            },
        )
        .ok_or(KernelGenError::Unsupported {
            request: "fused_views_vec4",
            reason: "leaf layout is not 4-element vector-aligned or inner-broadcast",
        })?;
        leaf_modes.push((eff, base, mode));
    }
    for step in &k.steps {
        if !is_vec4_f32_op(step.op) {
            return Err(KernelGenError::Unsupported {
                request: "fused_views_vec4",
                reason: "step op has no lanewise vec4 f32 lowering",
            });
        }
    }

    let out_strides = row_major_strides(out_shape);
    let n = k.n_leaves();
    let vec4_ty = Ty::Vec {
        elem: Box::new(Ty::F32),
        lanes: 4,
    };

    let mut locals = vec![ld(Ty::Unit, false)];
    for _ in 0..n {
        locals.push(ld(slice_dtype(Ty::F32, false), false));
    }
    locals.push(ld(slice_dtype(Ty::F32, true), true));
    let mut al = Alloc::new(locals);
    let out_local = local((n + 1) as u32);

    let g = al.add(Ty::Usize, false);
    let cmp = al.add(Ty::Bool, false);
    let flat = al.add(Ty::Usize, false);
    let scratch = OffsetScratch::new(&mut al);
    let leaf_off: Vec<Local> = (0..n).map(|_| al.add(Ty::Usize, true)).collect();
    let leaf_val: Vec<Local> = (0..n).map(|_| al.add(vec4_ty.clone(), false)).collect();
    let step_reg: Vec<Local> = (0..k.steps.len())
        .map(|_| al.add(vec4_ty.clone(), false))
        .collect();

    let mut body: Vec<Statement> = Vec::new();
    body.push(Statement::Assign(
        Place::local(flat),
        Rvalue::BinaryOp(
            BinOp::Mul,
            copy(Place::local(g)),
            Operand::Const(Constant::Usize(4)),
        ),
    ));

    for (li, (eff, base, mode)) in leaf_modes.iter().enumerate() {
        let off = leaf_off[li];
        emit_view_offset(&scratch, &out_strides, eff, *base, flat, off, &mut body);
        let param = local((li + 1) as u32);
        match mode {
            Vec4ReadMode::VectorLoad => {
                body.push(Statement::Assign(
                    Place::local(leaf_val[li]),
                    Rvalue::VectorLoad {
                        place: elem(param, off),
                        align_bytes: 16,
                    },
                ));
            }
            Vec4ReadMode::Splat => {
                let scalar = al.add(Ty::F32, false);
                body.push(Statement::Assign(
                    Place::local(scalar),
                    Rvalue::Use(copy(elem(param, off))),
                ));
                body.push(Statement::Assign(
                    Place::local(leaf_val[li]),
                    Rvalue::VectorSplat(copy(Place::local(scalar))),
                ));
            }
        }
    }

    let resolve = |inp: &FusedInput,
                   al: &mut Alloc,
                   body: &mut Vec<Statement>|
     -> Result<Operand, KernelGenError> {
        Ok(match inp {
            FusedInput::Leaf(j) => copy(Place::local(leaf_val[j.index()])),
            FusedInput::Step(s) => copy(Place::local(step_reg[s.index()])),
            FusedInput::Lit(c) => {
                let splat = al.add(vec4_ty.clone(), false);
                body.push(Statement::Assign(
                    Place::local(splat),
                    Rvalue::VectorSplat(Operand::Const(Constant::F32(*c))),
                ));
                copy(Place::local(splat))
            }
            FusedInput::LitI32(_) | FusedInput::LeafLane { .. } => {
                return Err(KernelGenError::ForeignToRegion {
                    generator: "fused_views_vec4",
                    what: format!("non-f32 input {inp:?} in vec4 float region"),
                });
            }
        })
    };

    for (s, step) in k.steps.iter().enumerate() {
        let mut operands = Vec::with_capacity(step.inputs.len());
        for inp in &step.inputs {
            operands.push(resolve(inp, &mut al, &mut body)?);
        }
        let rv = match step.op {
            FusedScalarOp::Binary(op @ (BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div)) => {
                let (lhs, rhs) = canonical_binary_operands(
                    is_commutative_float_binop(op),
                    &operands[0],
                    &operands[1],
                );
                Rvalue::BinaryOp(op, lhs, rhs)
            }
            FusedScalarOp::Unary(UnOp::Neg) => Rvalue::UnaryOp(UnOp::Neg, operands[0].clone()),
            FusedScalarOp::Recip => {
                let one = al.add(vec4_ty.clone(), false);
                body.push(Statement::Assign(
                    Place::local(one),
                    Rvalue::VectorSplat(Operand::Const(Constant::F32(1.0))),
                ));
                Rvalue::BinaryOp(BinOp::Div, copy(Place::local(one)), operands[0].clone())
            }
            _ => unreachable!("checked by is_vec4_f32_op"),
        };
        body.push(Statement::Assign(Place::local(step_reg[s]), rv));
    }

    let out_val = resolve(&k.output, &mut al, &mut body)?;
    body.push(Statement::VectorStore {
        place: elem(out_local, g),
        value: out_val,
    });

    let groups = out_numel / 4;
    let bb1 = BasicBlock {
        statements: vec![Statement::Assign(
            Place::local(cmp),
            Rvalue::BinaryOp(
                BinOp::Lt,
                copy(Place::local(g)),
                Operand::Const(Constant::Usize(groups as u64)),
            ),
        )],
        terminator: guard(cmp, 3, 2),
    };
    let bb2 = BasicBlock {
        statements: body,
        terminator: Terminator::Return,
    };
    let bb3 = BasicBlock {
        statements: vec![],
        terminator: Terminator::Return,
    };
    Ok(pointwise_body(
        name,
        (n + 1) as u32,
        al,
        g,
        PointwiseBlocks {
            check: bb1,
            work: bb2,
            exit: bb3,
        },
        x_groups,
    ))
}

/// Typed-I32 fused elementwise kernel. Locals, buffers, and literals stay I32; comparison steps write
/// I32 0/1. This is the exact-word counterpart of [`fused_views`], with the same optional 2-D grid fold
/// (`x_groups: None` keeps the original flat
/// `ThreadIndexCall(X)` body; `Some(xg)` must match
/// the launch's `x_groups` (`kg::fold_groups`), and the caller must bake `workgroup_size[0] =
/// ELEMENTWISE_2D_WORKGROUP_SIZE`).
pub(crate) fn fused_i32_views_grid(
    name: &str,
    out_shape: &[usize],
    leaf_shapes: &[&[usize]],
    leaf_layouts: &[Layout],
    k: &FusedKernel,
    x_groups: Option<usize>,
) -> Result<Body, KernelGenError> {
    fused_i32_views_grid_pack(name, out_shape, leaf_shapes, leaf_layouts, k, x_groups, &[])
}

/// [`fused_i32_views_grid`] with a last-axis packed store. `pack` locals are written as consecutive
/// lanes of `out_shape`'s last axis. The launch covers the prefix numel, not the packed numel.
pub(crate) fn fused_i32_views_grid_pack(
    name: &str,
    out_shape: &[usize],
    leaf_shapes: &[&[usize]],
    leaf_layouts: &[Layout],
    k: &FusedKernel,
    x_groups: Option<usize>,
    pack: &[FusedInput],
) -> Result<Body, KernelGenError> {
    if leaf_shapes.len() != k.n_leaves() {
        return Err(KernelGenError::CountMismatch {
            generator: "fused_i32_views_grid_pack",
            what: "leaf shape count".to_string(),
            expected: k.n_leaves(),
            actual: leaf_shapes.len(),
        });
    }
    if leaf_layouts.len() != k.n_leaves() {
        return Err(KernelGenError::CountMismatch {
            generator: "fused_i32_views_grid_pack",
            what: "leaf layout count".to_string(),
            expected: k.n_leaves(),
            actual: leaf_layouts.len(),
        });
    }
    let float_leaves = k
        .leaf_tys
        .iter()
        .filter(|&&leaf| leaf != LeafTy::I32)
        .count();
    if k.leaf_tys.len() != k.n_leaves() || float_leaves != 0 {
        return Err(KernelGenError::NotEqualTo {
            generator: "fused_i32_views_grid_pack",
            dim: "F32 leaves of an exact-I32 region".to_string(),
            value: float_leaves,
            expected: 0,
        });
    }
    let lanes = pack.len();
    let index_shape: Vec<usize> = if lanes == 0 {
        out_shape.to_vec()
    } else {
        let out_last = out_shape.last().copied().unwrap_or(0);
        if out_last != lanes {
            return Err(KernelGenError::CountMismatch {
                generator: "fused_i32_views_grid_pack",
                what: "packed fused output last axis vs pack width".to_string(),
                expected: lanes,
                actual: out_last,
            });
        }
        let mut shape = out_shape.to_vec();
        if let Some(last) = shape.last_mut() {
            *last = 1;
        }
        if shape.is_empty() {
            shape.push(1);
        }
        shape
    };
    let out_strides = row_major_strides(&index_shape);
    let n = k.n_leaves();

    let mut locals = vec![ld(Ty::Unit, false)];
    for _ in 0..n {
        locals.push(ld(slice_dtype(Ty::I32, false), false));
    }
    locals.push(ld(slice_dtype(Ty::I32, true), true));
    let mut al = Alloc::new(locals);
    let out_local = local((n + 1) as u32);

    let i = al.add(Ty::Usize, false);
    let len = al.add(Ty::Usize, false);
    let cmp = al.add(Ty::Bool, false);
    let scratch = OffsetScratch::new(&mut al);
    let leaf_off: Vec<Local> = (0..n).map(|_| al.add(Ty::Usize, true)).collect();
    let leaf_val: Vec<Local> = (0..n).map(|_| al.add(Ty::I32, false)).collect();
    let step_reg: Vec<Local> = (0..k.steps.len()).map(|_| al.add(Ty::I32, false)).collect();
    let store_off = if lanes == 0 {
        None
    } else {
        Some(al.add(Ty::Usize, false))
    };
    let cu = |x: usize| Operand::Const(Constant::Usize(x as u64));

    let mut used_leaf = vec![false; n];
    let mut used_lanes: Vec<(LeafId, LaneId)> = Vec::new();
    let mut mark = |inp: &FusedInput| match inp {
        FusedInput::Leaf(j) => used_leaf[j.index()] = true,
        FusedInput::LeafLane { leaf, lane } => used_lanes.push((*leaf, *lane)),
        _ => {}
    };
    for step in &k.steps {
        for inp in &step.inputs {
            mark(inp);
        }
    }
    mark(&k.output);
    for packed in pack {
        mark(packed);
    }
    used_lanes.sort_unstable();
    used_lanes.dedup();
    let mut lane_val: HashMap<(LeafId, LaneId), Local> = HashMap::new();
    for &(leaf, lane) in &used_lanes {
        lane_val.insert((leaf, lane), al.add(Ty::I32, false));
    }

    let mut body: Vec<Statement> = Vec::new();
    for (li, lshape) in leaf_shapes.iter().enumerate() {
        if !used_leaf[li] {
            continue;
        }
        let (eff, base) = view_eff_strides(&index_shape, lshape, &leaf_layouts[li]);
        let off = leaf_off[li];
        emit_view_offset(&scratch, &out_strides, &eff, base, i, off, &mut body);
        body.push(Statement::Assign(
            Place::local(leaf_val[li]),
            Rvalue::Use(copy(elem(local((li + 1) as u32), off))),
        ));
    }
    for &(leaf, lane) in &used_lanes {
        let lshape = leaf_shapes[leaf.index()];
        let layout = &leaf_layouts[leaf.index()];
        let (eff, base) = view_eff_strides(&index_shape, lshape, layout);
        let off = leaf_off[leaf.index()];
        emit_view_offset(&scratch, &out_strides, &eff, base, i, off, &mut body);
        let last_stride = layout.strides.last().copied().unwrap_or(1);
        if lane.index() != 0 && last_stride != 0 {
            body.push(Statement::Assign(
                Place::local(off),
                Rvalue::BinaryOp(
                    BinOp::Add,
                    copy(Place::local(off)),
                    cu(lane.index() * last_stride),
                ),
            ));
        }
        body.push(Statement::Assign(
            Place::local(lane_val[&(leaf, lane)]),
            Rvalue::Use(copy(elem(local((leaf.index() + 1) as u32), off))),
        ));
    }

    let resolve = |inp: &FusedInput| -> Result<Operand, KernelGenError> {
        Ok(match inp {
            FusedInput::Leaf(j) => copy(Place::local(leaf_val[j.index()])),
            FusedInput::LeafLane { leaf, lane } => copy(Place::local(lane_val[&(*leaf, *lane)])),
            FusedInput::Step(s) => copy(Place::local(step_reg[s.index()])),
            FusedInput::LitI32(c) => Operand::Const(Constant::I32(*c)),
            FusedInput::Lit(_) => {
                return Err(KernelGenError::ForeignToRegion {
                    generator: "fused_i32_views_grid_pack",
                    what: format!("the f32 literal {inp:?} in an I32 region"),
                });
            }
        })
    };
    for (s, step) in k.steps.iter().enumerate() {
        let operands = step
            .inputs
            .iter()
            .map(&resolve)
            .collect::<Result<Vec<Operand>, _>>()?;
        emit_scalar_op_i32(step_reg[s], step.op, &operands, &mut al, &mut body)?;
    }
    if lanes == 0 {
        body.push(Statement::Assign(
            elem(out_local, i),
            Rvalue::Use(resolve(&k.output)?),
        ));
    } else {
        let store_off = store_off.expect("packed fused store allocates an offset local");
        for (lane, packed) in pack.iter().enumerate() {
            body.push(Statement::Assign(
                Place::local(store_off),
                Rvalue::BinaryOp(BinOp::Mul, copy(Place::local(i)), cu(lanes)),
            ));
            body.push(Statement::Assign(
                Place::local(store_off),
                Rvalue::BinaryOp(BinOp::Add, copy(Place::local(store_off)), cu(lane)),
            ));
            body.push(Statement::Assign(
                elem(out_local, store_off),
                Rvalue::Use(resolve(packed)?),
            ));
        }
    }

    let mut bb1_stmts = vec![Statement::Assign(
        Place::local(len),
        Rvalue::Len(Place::local(out_local)),
    )];
    if lanes != 0 {
        bb1_stmts.push(Statement::Assign(
            Place::local(len),
            Rvalue::BinaryOp(BinOp::Div, copy(Place::local(len)), cu(lanes)),
        ));
    }
    bb1_stmts.push(Statement::Assign(
        Place::local(cmp),
        Rvalue::BinaryOp(BinOp::Lt, copy(Place::local(i)), copy(Place::local(len))),
    ));
    let bb1 = BasicBlock {
        statements: bb1_stmts,
        terminator: guard(cmp, 3, 2),
    };
    let bb2 = BasicBlock {
        statements: body,
        terminator: Terminator::Return,
    };
    let bb3 = BasicBlock {
        statements: vec![],
        terminator: Terminator::Return,
    };
    Ok(pointwise_body(
        name,
        (n + 1) as u32,
        al,
        i,
        PointwiseBlocks {
            check: bb1,
            work: bb2,
            exit: bb3,
        },
        x_groups,
    ))
}

/// The blocks a pointwise body's emitter built, blocks 1 to 3 of the body.
pub(super) struct PointwiseBlocks {
    /// The bounds check, entered with the flat element index.
    pub(super) check: BasicBlock,
    /// The element's work.
    pub(super) work: BasicBlock,
    /// The early exit.
    pub(super) exit: BasicBlock,
}

/// The body of a one-thread-per-element pointwise kernel from its blocks, whose check reads the flat element
/// index `i`. `x_groups: None` reads the flat thread index; `Some(xg)` reads the 2-D folded grid
/// (`i = (GroupY * xg + GroupX) * wg + LocalX`), which the launch's `x_groups` (`fold_groups`) and workgroup
/// width must match.
pub(super) fn pointwise_body(
    name: &str,
    param_count: u32,
    mut al: Alloc,
    i: Local,
    blocks: PointwiseBlocks,
    x_groups: Option<usize>,
) -> Body {
    let PointwiseBlocks {
        check: bb1,
        work: bb2,
        exit: bb3,
    } = blocks;
    let cu = |x: usize| Operand::Const(Constant::Usize(x as u64));
    match x_groups {
        None => {
            let bb0 = BasicBlock {
                statements: vec![],
                terminator: Terminator::ThreadIndexCall {
                    destination: Place::local(i),
                    dim: IndexAxis::X,
                    target: BlockId { index: 1 },
                },
            };
            Body::new(name, param_count, al.locals, vec![bb0, bb1, bb2, bb3])
        }
        Some(xg) => {
            let wg = crate::elementwise::ELEMENTWISE_2D_WORKGROUP_SIZE;
            let gx = al.add(Ty::Usize, false);
            let gy = al.add(Ty::Usize, false);
            let group_id = al.add(Ty::Usize, false);
            let lane = al.add(Ty::Usize, false);
            let gy_idx: u32 = 4;
            let lane_idx: u32 = 5;
            let combine_idx: u32 = 6;
            let bb0 = BasicBlock {
                statements: vec![],
                terminator: Terminator::ThreadIndexCall {
                    destination: Place::local(gx),
                    dim: IndexAxis::GroupX,
                    target: BlockId { index: gy_idx },
                },
            };
            let bb_gy = BasicBlock {
                statements: vec![],
                terminator: Terminator::ThreadIndexCall {
                    destination: Place::local(gy),
                    dim: IndexAxis::GroupY,
                    target: BlockId { index: lane_idx },
                },
            };
            let bb_lane = BasicBlock {
                statements: vec![],
                terminator: Terminator::ThreadIndexCall {
                    destination: Place::local(lane),
                    dim: IndexAxis::LocalX,
                    target: BlockId { index: combine_idx },
                },
            };
            let bb_combine = BasicBlock {
                statements: vec![
                    Statement::Assign(
                        Place::local(group_id),
                        Rvalue::BinaryOp(BinOp::Mul, copy(Place::local(gy)), cu(xg)),
                    ),
                    Statement::Assign(
                        Place::local(group_id),
                        Rvalue::BinaryOp(
                            BinOp::Add,
                            copy(Place::local(group_id)),
                            copy(Place::local(gx)),
                        ),
                    ),
                    Statement::Assign(
                        Place::local(i),
                        Rvalue::BinaryOp(BinOp::Mul, copy(Place::local(group_id)), cu(wg)),
                    ),
                    Statement::Assign(
                        Place::local(i),
                        Rvalue::BinaryOp(
                            BinOp::Add,
                            copy(Place::local(i)),
                            copy(Place::local(lane)),
                        ),
                    ),
                ],
                terminator: Terminator::Goto {
                    target: BlockId { index: 1 },
                },
            };
            Body::new(
                name,
                param_count,
                al.locals,
                vec![bb0, bb1, bb2, bb3, bb_gy, bb_lane, bb_combine],
            )
        }
    }
}
