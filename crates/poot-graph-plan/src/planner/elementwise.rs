//! Elementwise, reduction, fused-region and fused-RoPE equation planning.

use super::{
    Atom, BinOp, Capability, ContractionHead, DType, ElementwiseBinOp, ElementwiseUnOp, Eqn,
    KernelRequest, Lowering, OpKind, PlanError, Planned, PointwiseForm, PointwiseSpec, RedOp,
    RopeKernelSpec, RowSpec, RowStep, Scalar, ValueId, ViewOperand, fty_ty, kg, value_ids,
};
use crate::kernel_mapping::{
    check_widening_step, float_region_leaf_storage, map_fused_input, map_fused_input_i32,
    map_fused_local, map_fused_op, map_fused_op_i32, map_mixed_input_i32, map_pointwise_step,
    map_unary, narrowing_store_op,
};
use crate::planner::{GraphTables, Layout, PlanCtx, StorageDtypes};
use crate::predicates::{
    ELEMENTWISE_2D_WIDTH, LayoutDemand, elementwise_fold, row_parallel_schedule,
};
use crate::refusal::Site;
use crate::{Binding, Sink, Source};
use poot_graph_ir::LocalId;
use poot_graph_ir::{FusedOp, FusedOperand, RowRegion};

/// Whether this family lowers `op` over these storage dtypes. A packed E4M3FN payload is never an
/// elementwise operand; a 2-byte float output is wired for the pointwise and reduce bodies but not for the
/// fused-region, fused-row and RoPE bodies, which compute over f32 storage.
pub(super) fn admits_dtypes(op: &OpKind, dtypes: StorageDtypes) -> Result<(), Capability> {
    if dtypes.touches_e4m3fn() {
        return Err(Capability::E4m3Storage);
    }
    match op {
        // A row or pointwise region whose last step narrows its f32 result stores a two-byte float (POOT-1448),
        // and a row region whose primary output writes into a half-dtype state sink narrows on store; its
        // lowering decides whether the target has the store.
        OpKind::FusedRow(region)
            if region.narrowed_output() == Some(dtypes.out)
                || region.output_sink_base().is_some() =>
        {
            Ok(())
        }
        OpKind::Fused(region) if region.narrowed_output() == Some(dtypes.out) => Ok(()),
        OpKind::Rope { .. } | OpKind::Fused(_) | OpKind::FusedRow(_) if dtypes.out_is_half() => {
            Err(Capability::DtypeLowering)
        }
        _ => Ok(()),
    }
}

/// What this family needs of the layout it reads operand `position` (the value `value`) through. Every pointwise
/// op reads its leaves through their layouts (the pointwise synthesizer, `fused_views`): an elementwise `Binary`,
/// a `Unary`, a `Fused` region of f32 or exact-I32 leaves, a `FusedRow` of f32 leaves, and an F32 `Reduce`
/// through [`LayoutDemand::RowCoalesced`] (so transposed non-last reduces promote to zero-copy views while
/// non-dense row-strided column slices materialize a coalesced copy). A two-byte leaf, a `Select` and a `Rope`
/// read flat.
pub(super) fn layout_demand(g: GraphTables<'_>, eqn: &Eqn, value: ValueId) -> LayoutDemand {
    let dtype = g.aval(value).dtype;
    let words = matches!(dtype, DType::F32 | DType::I32);
    match &eqn.op {
        OpKind::Binary(_) | OpKind::Unary(_) | OpKind::Fused(_) if words => LayoutDemand::Any,
        OpKind::FusedRow(_) if dtype == DType::F32 => LayoutDemand::Any,
        OpKind::Reduce { .. } if dtype == DType::F32 => LayoutDemand::RowCoalesced,
        _ => LayoutDemand::Dense,
    }
}

/// The element type a one-step pointwise kernel reads its leaves as: the equation's own dtype (an exact-I32
/// word, an F32, or a two-byte float computed in F32 and rounded back). Any other dtype has no lowering.
fn leaf_ty_of(site: Site<'_>, dtype: DType) -> Result<kg::LeafTy, PlanError> {
    match dtype {
        DType::F32 => Ok(kg::LeafTy::F32),
        DType::I32 => Ok(kg::LeafTy::I32),
        DType::BF16 => Ok(kg::LeafTy::BF16),
        DType::F16 => Ok(kg::LeafTy::F16),
        _ => Err(site.refuse(Capability::DtypeLowering)),
    }
}

/// Lower a [`poot_graph_ir::RowRegion`]'s steps, output, and side outputs into [`kg::RowOp`]s.
///
/// Any leaf read by a per-row scalar step (`shape[axis] == 1` while `n_cols > 1`) is hoisted into a
/// leading [`kg::RowOp::ScalarLeaf`] step so `RowKernel::kinds` keeps those steps classified as
/// `RowKind::Scalar` instead of widening them to full-row writes. Regions with no such leaf emit
/// the original steps with zero renumbering.
fn lower_row_steps(
    site: Site<'_>,
    region: &poot_graph_ir::RowRegion,
    operand_types: &[poot_graph_ir::TensorType],
    n_cols: usize,
    stores_narrow: poot_target::TwoByteFloats,
) -> Result<(Vec<kg::RowOp>, kg::RowValue, Vec<kg::RowValue>), PlanError> {
    let local_tys = region
        .local_types(operand_types)
        .map_err(|_| site.refuse(Capability::RowRegionWithoutReduction))?;
    let mut scalar_leaf_step: Vec<Option<usize>> = vec![None; region.n_inputs];
    let mut steps: Vec<kg::RowOp> = Vec::new();
    if n_cols > 1 {
        let mut mark_scalar_leaf = |id: LocalId| {
            let idx = id.index();
            if idx < region.n_inputs && scalar_leaf_step[idx].is_none() {
                let leaf_shape = &operand_types[idx].shape;
                if leaf_shape.last().copied().unwrap_or(1) == 1 {
                    let step_idx = steps.len();
                    scalar_leaf_step[idx] = Some(step_idx);
                    steps.push(kg::RowOp::ScalarLeaf {
                        leaf: kg::LeafId::new(idx),
                    });
                }
            }
        };
        for (j, st) in region.steps.iter().enumerate() {
            let is_scalar_step = local_tys[region.n_inputs + j]
                .shape
                .last()
                .copied()
                .unwrap_or(1)
                == 1;
            if is_scalar_step && let RowStep::Pointwise { inputs, .. } = st {
                for operand in inputs {
                    if let FusedOperand::Local(id) = operand {
                        mark_scalar_leaf(*id);
                    }
                }
            }
        }
        if region.output.index() < region.n_inputs {
            mark_scalar_leaf(region.output);
        }
        for &side in &region.side_outputs {
            if side.index() < region.n_inputs {
                mark_scalar_leaf(side);
            }
        }
    }
    let prefix = steps.len();
    let map_input = |o: &FusedOperand| -> Result<kg::FusedInput, PlanError> {
        match o {
            FusedOperand::Local(id) if id.index() < region.n_inputs => {
                if let Some(step_idx) = scalar_leaf_step[id.index()] {
                    Ok(kg::FusedInput::Step(kg::StepId::new(step_idx)))
                } else {
                    Ok(kg::FusedInput::Leaf(kg::LeafId::new(id.index())))
                }
            }
            FusedOperand::Local(id) => Ok(kg::FusedInput::Step(kg::StepId::new(
                prefix + (id.index() - region.n_inputs),
            ))),
            other => map_fused_input(site, other, region.n_inputs),
        }
    };
    let map_value = |id: LocalId| -> kg::RowValue {
        if id.index() < region.n_inputs {
            if let Some(step_idx) = scalar_leaf_step[id.index()] {
                kg::RowValue::Step(kg::StepId::new(step_idx))
            } else {
                kg::RowValue::Leaf(kg::LeafId::new(id.index()))
            }
        } else {
            kg::RowValue::Step(kg::StepId::new(prefix + (id.index() - region.n_inputs)))
        }
    };
    let narrowed = region.narrowed_output();
    let last_step = region.steps.len().checked_sub(1);
    for (j, st) in region.steps.iter().enumerate() {
        let lowered = match st {
            RowStep::Pointwise { op, inputs } => kg::RowOp::Pointwise {
                op: match narrowed {
                    Some(to) if Some(j) == last_step => {
                        narrowing_store_op(site, to, stores_narrow)?
                    }
                    _ => {
                        check_widening_step(site, *op, inputs, |id| id.index() < region.n_inputs)?;
                        map_fused_op(site, *op)?
                    }
                },
                inputs: inputs
                    .iter()
                    .map(&map_input)
                    .collect::<Result<Vec<_>, PlanError>>()?,
            },
            RowStep::Reduce { op, input } => kg::RowOp::Reduce {
                op: match op {
                    RedOp::Sum => kg::RowReduce::Sum,
                    RedOp::Max => kg::RowReduce::Max,
                },
                input: map_input(input)?,
            },
            RowStep::Reshape { .. }
            | RowStep::Rope { .. }
            | RowStep::WriteSlice { .. }
            | RowStep::ScatterRows { .. } => {
                unreachable!("regions with post-ops route through plan_fused_row_arms")
            }
        };
        steps.push(lowered);
    }
    let output = map_value(region.output);
    let side_outputs = region.side_outputs.iter().copied().map(map_value).collect();
    Ok((steps, output, side_outputs))
}

/// Plan one elementwise-family equation (Binary/Select/Unary/Rope/Reduce/Fused/FusedRow).
pub(super) fn plan(ctx: &PlanCtx<'_>, lowering: Lowering<'_>) -> Result<Planned, PlanError> {
    let PlanCtx {
        g,
        eqn,
        out_shape,
        out_numel,
        odt,
        views,
        limits,
        const_lanes,
        ..
    } = *ctx;
    let site = Site::new(g, eqn, lowering.id(), limits);
    let shape = |vid: ValueId| g.aval(vid).shape.clone();
    let layout_of = |vid: ValueId| -> Layout {
        // The residual layout: the dispatch binds the operand's root at the view's own `bound`.
        views
            .get(&vid)
            .map(|view| view.layout.clone())
            .unwrap_or_else(|| Layout::contiguous(&shape(vid)))
    };
    // Every input read through its layout (a strided view, or the row-major default).
    let leaves = |ids: &[ValueId]| -> Vec<ViewOperand> {
        ids.iter()
            .map(|&v| ViewOperand {
                shape: shape(v),
                layout: layout_of(v),
            })
            .collect()
    };
    let ids = value_ids(eqn);
    let fty = |dtype| fty_ty(dtype).ok_or_else(|| site.refuse(Capability::DtypeLowering));
    // The launch decision (card 159, card 181 Bug 2): past the grid cap at the narrow workgroup, a
    // one-thread-per-element kernel runs at the wide one, and past it at the wide one (`is_elementwise_2d`)
    // it folds onto a 2-D grid, because a flat X dispatch cannot clear wgpu's `gridDim.x` cap however large
    // `workgroup_size` gets. The fold carries the width, so `generate` bakes the body's workgroup and derives
    // the matching `x_groups` and grid from the same decision.
    let fold = match lowering {
        Lowering::Gpu { caps, .. } => elementwise_fold(g, eqn, out_shape, out_numel, caps),
        // A sequential loop has no grid to fold onto.
        Lowering::Aie { .. } => kg::Fold::flat(out_numel),
    };
    let float_form = |leaf_operands: &[ViewOperand], kernel: &kg::FusedKernel| match lowering {
        Lowering::Gpu { caps, .. }
            if out_numel >= kg::Workgroup::LARGE_LAUNCH_THREADS
                && kg::PointwiseSpec::supports_vec4(out_shape, leaf_operands, kernel) =>
        {
            let groups = out_numel / 4;
            let two_d = groups > caps.max_grid[0] as usize * ELEMENTWISE_2D_WIDTH;
            PointwiseForm::FloatVec4 {
                fold: kg::Fold::new_for_elements(out_numel, groups, two_d, caps),
            }
        }
        _ => PointwiseForm::Float { fold },
    };
    let generate = |request: KernelRequest| Planned::lowered(site, request, lowering);
    let planned = match &eqn.op {
        OpKind::Binary(bop) => {
            match eqn.inputs.as_slice() {
                [Atom::Value(a), Atom::Value(b)] if g.aval(*a).dtype != g.aval(*b).dtype => {
                    return Err(site.refuse(Capability::DtypeLowering));
                }
                [Atom::Value(_), Atom::Value(_) | Atom::Lit(_)] => {}
                [Atom::Lit(_), _] => {
                    return Err(site.refuse(Capability::LiteralFirstOperand));
                }
                inputs => {
                    return Err(site.refuse(Capability::OperandCount {
                        expected: 2,
                        actual: inputs.len(),
                    }));
                }
            }
            let exact_i32 = odt == DType::I32;
            if odt == DType::I32 && *bop == ElementwiseBinOp::Div {
                return Err(site.refuse(Capability::ExactI32Op));
            }
            if odt == DType::I32
                && *bop == ElementwiseBinOp::RemU
                && matches!(eqn.inputs.as_slice(), [_, Atom::Lit(Scalar::I32(0))])
            {
                return Err(site.refuse(Capability::ExactI32Op));
            }
            // The equation is one pointwise step: `op` over the first operand and the second, which is another
            // leaf (broadcast into the output, each read through its layout) or an inline literal (card 181 Bug 2:
            // the scalar form, e.g. the attention-score `* scale`, folds onto the same 2-D grid).
            let op = if exact_i32 {
                map_fused_op_i32(site, FusedOp::Binary(*bop))?
            } else {
                map_fused_op(site, FusedOp::Binary(*bop))?
            };
            let leaf_ty = leaf_ty_of(site, odt)?;
            let (second, leaf_count) = match &eqn.inputs[1] {
                Atom::Lit(Scalar::F32(_)) if exact_i32 => {
                    return Err(site.refuse(Capability::DtypeLowering));
                }
                Atom::Lit(Scalar::F32(v)) => (kg::FusedInput::Lit(*v), 1),
                Atom::Lit(Scalar::I32(v)) if exact_i32 => (kg::FusedInput::LitI32(*v), 1),
                Atom::Lit(Scalar::I32(v)) => (kg::FusedInput::Lit(*v as f32), 1),
                Atom::Value(_) => (kg::FusedInput::Leaf(kg::LeafId::new(1)), 2),
            };
            // Layout safety (spec 132): each operand's strides and offset are baked into the generated body,
            // so they are part of the request: two equations with the same shapes but a different source
            // layout (one a plain buffer, one a view) are different kernels.
            let leaf_operands = leaves(&ids[..leaf_count]);
            let kernel = kg::FusedKernel::one_step(
                op,
                vec![leaf_ty; leaf_count],
                vec![kg::FusedInput::Leaf(kg::LeafId::new(0)), second],
            );
            let form = if exact_i32 {
                PointwiseForm::ExactI32 { fold }
            } else {
                float_form(&leaf_operands, &kernel)
            };
            generate(KernelRequest::Pointwise(PointwiseSpec {
                out_shape: out_shape.to_vec(),
                numel: out_numel,
                leaves: leaf_operands,
                kernel,
                form,
            }))?
        }
        OpKind::Select => {
            // The condition leaf is an I32 word; the branches are I32 (exact-I32 form), F32 or a two-byte
            // float (float form). A two-byte branch is moved as stored, so it needs a native lane for its
            // dtype (raw Vulkan supports F16, ROCm/PTX support both, wgpu/AIE support neither).
            let branch = match odt {
                DType::I32 => kg::LeafTy::I32,
                DType::F32 => kg::LeafTy::F32,
                DType::BF16
                    if matches!(
                        lowering,
                        Lowering::Gpu { caps, .. } if caps.two_byte_floats.bf16
                    ) =>
                {
                    kg::LeafTy::BF16
                }
                DType::F16
                    if matches!(
                        lowering,
                        Lowering::Gpu { caps, .. } if caps.two_byte_floats.f16
                    ) =>
                {
                    kg::LeafTy::F16
                }
                _ => return Err(site.refuse(Capability::DtypeLowering)),
            };
            // A value operand is a leaf of the kernel; a branch literal is inline in the step. The condition is
            // always a leaf: a literal condition is a constant branch, which the planner's grammar has no
            // kernel for.
            let mut leaf_tys = vec![kg::LeafTy::I32];
            let mut select_inputs = vec![kg::FusedInput::Leaf(kg::LeafId::new(0))];
            let (condition, branches) = eqn.inputs.split_first().ok_or_else(|| {
                site.refuse(Capability::OperandCount {
                    expected: 3,
                    actual: 0,
                })
            })?;
            if matches!(condition, Atom::Lit(_)) {
                return Err(site.refuse(Capability::LiteralFirstOperand));
            }
            for operand in branches {
                select_inputs.push(match operand {
                    Atom::Value(_) => {
                        leaf_tys.push(branch);
                        kg::FusedInput::Leaf(kg::LeafId::new(leaf_tys.len() - 1))
                    }
                    Atom::Lit(Scalar::I32(word)) if odt == DType::I32 => {
                        kg::FusedInput::LitI32(*word)
                    }
                    Atom::Lit(Scalar::F32(value)) if odt == DType::F32 => {
                        kg::FusedInput::Lit(*value)
                    }
                    // Graph inference types a branch literal as its branch.
                    Atom::Lit(_) => return Err(site.refuse(Capability::DtypeLowering)),
                });
            }
            let kernel = kg::FusedKernel {
                leaf_tys,
                steps: vec![kg::ScalarStep {
                    op: kg::FusedScalarOp::Select,
                    inputs: select_inputs,
                }],
                output: kg::FusedInput::Step(kg::StepId::new(0)),
            };
            generate(KernelRequest::Pointwise(PointwiseSpec {
                out_shape: out_shape.to_vec(),
                numel: out_numel,
                leaves: leaves(&ids),
                kernel,
                form: if odt == DType::I32 {
                    PointwiseForm::ExactI32 { fold }
                } else {
                    PointwiseForm::Float { fold }
                },
            }))?
        }
        OpKind::Unary(uop) => {
            let op = if odt == DType::I32 {
                match uop {
                    ElementwiseUnOp::Not => map_fused_op_i32(site, FusedOp::Unary(*uop))?,
                    ElementwiseUnOp::Neg
                    | ElementwiseUnOp::Recip
                    | ElementwiseUnOp::Sqrt
                    | ElementwiseUnOp::Exp
                    | ElementwiseUnOp::Log
                    | ElementwiseUnOp::Tanh
                    | ElementwiseUnOp::Erf => {
                        return Err(site.refuse(Capability::ExactI32Op));
                    }
                }
            } else {
                map_unary(site, *uop)?
            };
            // A unary op never broadcasts: its operand has the output's shape, read through its layout.
            let leaf_operands = leaves(&ids[..1]);
            let kernel = kg::FusedKernel::one_step(
                op,
                vec![leaf_ty_of(site, odt)?],
                vec![kg::FusedInput::Leaf(kg::LeafId::new(0))],
            );
            let form = if odt == DType::I32 {
                PointwiseForm::ExactI32 { fold }
            } else {
                float_form(&leaf_operands, &kernel)
            };
            generate(KernelRequest::Pointwise(PointwiseSpec {
                out_shape: out_shape.to_vec(),
                numel: out_numel,
                leaves: leaf_operands,
                kernel,
                form,
            }))?
        }
        OpKind::Rope { rot } => {
            // Fused RoPE (transform::rope_fusion): one dispatch replacing the rotate-half
            // slice/slice/neg/concat/mul/mul/add chain. Inputs [x, cos, sin]; out shape == x. One
            // thread per output element, like concat2.
            generate(KernelRequest::Rope(RopeKernelSpec {
                dt: fty(odt)?,
                x_shape: shape(ids[0]),
                cos_shape: shape(ids[1]),
                rot: *rot,
                numel: out_numel,
                workgroup: lowering.workgroup(out_numel),
            }))?
        }
        OpKind::Reduce { op, axis, .. } => {
            let a = shape(ids[0]);
            if *axis != a.len() - 1 {
                return Err(site.refuse(Capability::NonLastAxisReduce { axis: *axis }));
            }
            let (kb, init) = match op {
                RedOp::Sum => (BinOp::Add, 0.0f32),
                RedOp::Max => (BinOp::Max, f32::NEG_INFINITY),
            };
            let cols = a[*axis];
            generate(KernelRequest::Row(RowSpec::ReduceLast {
                dt: fty(odt)?,
                op: kb,
                input: ViewOperand {
                    layout: layout_of(ids[0]),
                    shape: a,
                },
                cols,
                init_bits: init.to_bits(),
                numel: out_numel,
                workgroup: lowering.workgroup(out_numel),
            }))?
        }
        OpKind::Fused(region) => {
            // A region with an I32 output is exact-I32 end to end (and may pack its words). A float region
            // may still compute I32 steps: an exact producer chain, then the cast to f32 that feeds the
            // arithmetic after it.
            let exact_region = odt == DType::I32;
            let input_tys: Vec<_> = ids.iter().map(|&id| g.aval(id).clone()).collect();
            let locals = region
                .local_types(&input_tys)
                .expect("a validated fused region infers");
            let local_dtype = |local: LocalId| locals[local.index()].dtype;
            // A last step that narrows the region's f32 result is the body's narrow store (POOT-1448), which needs
            // native two-byte storage for that dtype (POOT-1778).
            let narrowed = region.narrowed_output();
            let stores_narrow = match lowering {
                Lowering::Gpu { caps, .. } => caps.two_byte_floats,
                Lowering::Aie { .. } => poot_target::TwoByteFloats::NONE,
            };
            let last_step = region.steps.len().checked_sub(1);
            let steps = region
                .steps
                .iter()
                .enumerate()
                .map(|(j, st)| {
                    let exact_step = local_dtype(LocalId::new(region.n_inputs + j)) == DType::I32;
                    let narrows_f32 = matches!(
                        st.inputs.as_slice(),
                        [FusedOperand::Local(input)] if local_dtype(*input) == DType::F32
                    );
                    let op = match narrowed {
                        Some(to) if Some(j) == last_step && narrows_f32 => {
                            narrowing_store_op(site, to, stores_narrow)?
                        }
                        _ => map_pointwise_step(site, st.op, &st.inputs, exact_step, local_dtype)?,
                    };
                    Ok(kg::ScalarStep {
                        op,
                        inputs: st
                            .inputs
                            .iter()
                            .map(|o| match (exact_region, exact_step) {
                                (true, _) => map_fused_input_i32(site, o, region.n_inputs),
                                (false, true) => map_mixed_input_i32(site, o, region.n_inputs),
                                (false, false) => map_fused_input(site, o, region.n_inputs),
                            })
                            .collect::<Result<Vec<_>, PlanError>>()?,
                    })
                })
                .collect::<Result<Vec<_>, PlanError>>()?;
            // An I32 leaf is a select condition, a cast operand or an exact-I32 step's word (a float region),
            // or one of an exact-I32 region's words.
            let leaf_tys = ids
                .iter()
                .map(|&id| match g.aval(id).dtype {
                    DType::I32 => kg::LeafTy::I32,
                    _ => kg::LeafTy::F32,
                })
                .collect();
            let kernel = kg::FusedKernel {
                leaf_tys,
                steps,
                output: map_fused_local(region.output, region.n_inputs),
            };
            let leaf_operands = leaves(&ids);
            // Card 159's row-fold pack (`region.pack`) launches one thread per packed lane.
            let form = if exact_region {
                let packed_threads = kg::packed_threads(out_numel, region.pack.len());
                PointwiseForm::ExactI32Packed {
                    pack: region
                        .pack
                        .iter()
                        .map(|&id| map_fused_local(id, region.n_inputs))
                        .collect(),
                    workgroup: lowering.workgroup(packed_threads),
                }
            } else {
                float_form(&leaf_operands, &kernel)
            };
            generate(KernelRequest::Pointwise(PointwiseSpec {
                out_shape: out_shape.to_vec(),
                numel: out_numel,
                leaves: leaf_operands,
                kernel,
                form,
            }))?
        }
        OpKind::FusedRow(region) => {
            if region.has_post_ops() {
                return plan_fused_row_arms(ctx, site, region, lowering, &layout_of);
            }
            // A last step that narrows the region's f32 result is the body's narrow store (POOT-1448), which needs
            // native two-byte storage for that dtype (POOT-1778).
            let stores_narrow = match lowering {
                Lowering::Gpu { caps, .. } => caps.two_byte_floats,
                Lowering::Aie { .. } => poot_target::TwoByteFloats::NONE,
            };
            let leaf_storage = ids
                .iter()
                .enumerate()
                .map(|(j, &id)| {
                    let packed = const_lanes.packed(j);
                    float_region_leaf_storage(site, g.aval(id).dtype, packed)
                })
                .collect::<Result<Vec<_>, PlanError>>()?;
            // The kernel walks the region's rows, whatever the shape of what it writes: the result and each side
            // output is a row or a per-row scalar of them (POOT-1456). A side output is stored f32.
            let operand_types: Vec<_> = eqn
                .inputs
                .iter()
                .map(|operand| match operand {
                    Atom::Value(v) => g.aval(*v).clone(),
                    Atom::Lit(scalar) => scalar.ty(),
                })
                .collect();
            let row_shape = region
                .row_shape(&operand_types)
                .ok()
                .flatten()
                .ok_or_else(|| site.refuse(Capability::RowRegionWithoutReduction))?;
            let side_types = region
                .side_output_types(&operand_types)
                .map_err(|_| site.refuse(Capability::RowRegionWithoutReduction))?;
            if side_types.iter().any(|ty| ty.dtype != DType::F32) {
                return Err(site.refuse(Capability::DtypeLowering));
            }
            let n_cols = row_shape[region.axis];
            let (steps, output, side_outputs) =
                lower_row_steps(site, region, &operand_types, n_cols, stores_narrow)?;
            let kernel = kg::RowKernel {
                n_leaves: region.n_inputs,
                leaf_storage,
                n_cols,
                steps,
                output,
                side_outputs,
            };
            let numel = row_shape.iter().product::<usize>().max(1);
            let num_rows = (numel / n_cols.max(1)).max(1);
            let leaf_operands = leaves(&ids);
            // One workgroup of `width` lanes per row (spec 013); an AIE core is one lane, the form of
            // the generator without workgroup memory.
            let (width, schedule) = match lowering {
                Lowering::Gpu { backend, caps } => row_parallel_schedule(
                    backend,
                    caps,
                    &row_shape,
                    num_rows,
                    n_cols,
                    &leaf_operands,
                    &kernel.leaf_storage,
                ),
                Lowering::Aie { .. } => (1, kg::RowSchedule::SCALAR),
            };
            generate(KernelRequest::Row(RowSpec::Fused {
                numel,
                row_shape,
                leaves: leaf_operands,
                kernel,
                width,
                schedule,
            }))?
        }
        OpKind::Iota { .. } => {
            unreachable!("plan_eqn refuses an unfolded Iota before dispatching to a family")
        }
        imported_ops!()
        | side_output_ops!()
        | packed_ops!()
        | sibling_ops!()
        | moe_ops!()
        | matmul_ops!()
        | attention_ops!()
        | scan_ops!()
        | block_top_k_ops!()
        | stable_rank_ops!()
        | cast_ops!()
        | movement_ops!()
        | sampling_ops!() => unreachable!("plan_eqn routes only elementwise ops here"),
    };
    Ok(planned)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ArmReadKind {
    Float,
    IndexI32,
}

/// Element type of a `FusedRow` state-write sink buffer on `caps`: F32 and F16 everywhere, BF16
/// where the device supports native two-byte floats (matching `movement::admits_dtypes`).
fn sink_store_ty(
    site: Site<'_>,
    dtype: DType,
    caps: &poot_target::DeviceCaps,
) -> Result<poot_kernel_ir::Ty, PlanError> {
    match dtype {
        DType::F32 => Ok(poot_kernel_ir::Ty::F32),
        DType::F16 => Ok(poot_kernel_ir::Ty::F16),
        DType::BF16 if caps.two_byte_floats.bf16 => Ok(poot_kernel_ir::Ty::BF16),
        _ => Err(site.refuse(Capability::DtypeLowering)),
    }
}

/// Plan a multi-arm / post-projection [`OpKind::FusedRow`] region carrying `RowStep::Reshape`,
/// `RowStep::Rope`, `RowStep::WriteSlice`, or `RowStep::ScatterRows` steps via
/// [`RowSpec::FusedArms`], binding only live read operands (omitting donated state `base` buffers).
fn plan_fused_row_arms(
    ctx: &PlanCtx<'_>,
    site: Site<'_>,
    region: &RowRegion,
    lowering: Lowering<'_>,
    layout_of: &dyn Fn(ValueId) -> Layout,
) -> Result<Planned, PlanError> {
    let Lowering::Gpu { backend, caps } = lowering else {
        return Err(site.refuse(Capability::GpuOnly));
    };
    let PlanCtx {
        g,
        eqn,
        const_lanes,
        ..
    } = *ctx;
    let operand_types: Vec<_> = eqn
        .inputs
        .iter()
        .map(|operand| match operand {
            Atom::Value(v) => g.aval(*v).clone(),
            Atom::Lit(scalar) => scalar.ty(),
        })
        .collect();
    let locals = region
        .local_types(&operand_types)
        .map_err(|_| site.refuse(Capability::RowRegionWithoutReduction))?;

    // Build a compact read-parameter table over only the equation operands actually read by the
    // kernel (omitting donated sink `base` buffers).
    let mut orig_to_read: std::collections::HashMap<usize, kg::LeafId> =
        std::collections::HashMap::new();
    let mut reads: Vec<Source> = Vec::new();
    let mut read_storage: Vec<poot_target::BufferStorage> = Vec::new();
    let mut read_views: Vec<ViewOperand> = Vec::new();

    // Map equation input position (which may include literals) to dense `value_ids(eqn)` index.
    let mut input_to_val_idx: Vec<Option<(usize, ValueId)>> = Vec::with_capacity(eqn.inputs.len());
    let mut val_cursor = 0usize;
    for operand in &eqn.inputs {
        match operand {
            Atom::Value(v) => {
                input_to_val_idx.push(Some((val_cursor, *v)));
                val_cursor += 1;
            }
            Atom::Lit(_) => input_to_val_idx.push(None),
        }
    }

    let mut bind_read = |orig_pos: usize, kind: ArmReadKind| -> Result<kg::LeafId, PlanError> {
        if let Some(&leaf) = orig_to_read.get(&orig_pos) {
            return Ok(leaf);
        }
        let Some(&(val_idx, val_id)) = input_to_val_idx.get(orig_pos).and_then(Option::as_ref)
        else {
            return Err(site.refuse(Capability::IndexOperand));
        };
        let aval = g.aval(val_id);
        let storage = match kind {
            ArmReadKind::IndexI32 => {
                if aval.dtype != DType::I32 {
                    return Err(site.refuse(Capability::IndexOperand));
                }
                poot_target::BufferStorage::i32()
            }
            ArmReadKind::Float => {
                float_region_leaf_storage(site, aval.dtype, const_lanes.packed(orig_pos))?
            }
        };
        let leaf = kg::LeafId::new(reads.len());
        orig_to_read.insert(orig_pos, leaf);
        reads.push(Source::Operand(val_idx));
        read_storage.push(storage);
        read_views.push(ViewOperand {
            shape: aval.shape.clone(),
            layout: layout_of(val_id),
        });
        Ok(leaf)
    };

    // Arms follow write-parameter order: side outputs first, primary output last.
    let output_locals: Vec<LocalId> = region
        .side_outputs
        .iter()
        .copied()
        .chain(std::iter::once(region.output))
        .collect();
    let mut common_cols: Option<usize> = None;
    let mut arms: Vec<kg::RowArmSpec> = Vec::with_capacity(output_locals.len());

    for out_local in output_locals {
        let mut cur = out_local;
        let step_of = |id: LocalId| -> Option<&RowStep> {
            region.steps.get(id.index().checked_sub(region.n_inputs)?)
        };

        // 1. Optional state-write sink at the tail of this arm.
        let (sink, expected_sink_rows) = match step_of(cur) {
            Some(RowStep::WriteSlice {
                base,
                update,
                index,
                axis,
            }) => {
                if base.index() >= region.n_inputs {
                    return Err(site.refuse(Capability::RowRegionWithoutReduction));
                }
                let base_ty = &locals[base.index()];
                let update_ty = &locals[update.index()];
                let out_ty = sink_store_ty(site, base_ty.dtype, caps)?;
                let base_rank = base_ty.shape.len();
                if base_rank < 2 || *axis >= base_rank - 1 || update_ty.shape[*axis] != 1 {
                    return Err(site.refuse(Capability::RowRegionWithoutReduction));
                }
                let slice_index = match index {
                    FusedOperand::Lit(Scalar::I32(k)) => {
                        let Ok(s) = usize::try_from(*k) else {
                            return Err(site.refuse(Capability::IndexOperand));
                        };
                        kg::KernelSliceIndex::Static(s)
                    }
                    FusedOperand::Local(id) if id.index() < region.n_inputs => {
                        kg::KernelSliceIndex::Runtime(bind_read(id.index(), ArmReadKind::IndexI32)?)
                    }
                    _ => return Err(site.refuse(Capability::IndexOperand)),
                };
                let outer: usize = base_ty.shape[..*axis].iter().product();
                let inner: usize = base_ty.shape[*axis + 1..base_rank - 1].iter().product();
                cur = *update;
                (
                    kg::KernelRowSink::WriteSlice {
                        out_ty,
                        base_shape: base_ty.shape.clone(),
                        axis: *axis,
                        index: slice_index,
                    },
                    Some(outer * inner),
                )
            }
            Some(RowStep::ScatterRows { base, src, slots }) => {
                if base.index() >= region.n_inputs || slots.index() >= region.n_inputs {
                    return Err(site.refuse(Capability::RowRegionWithoutReduction));
                }
                let base_ty = &locals[base.index()];
                let src_ty = &locals[src.index()];
                let out_ty = sink_store_ty(site, base_ty.dtype, caps)?;
                if base_ty.shape.len() < 2 || src_ty.shape.first() != Some(&1) {
                    return Err(site.refuse(Capability::RowRegionWithoutReduction));
                }
                let slots_read = bind_read(slots.index(), ArmReadKind::IndexI32)?;
                let slot_rows: usize = base_ty.shape[1..base_ty.shape.len() - 1].iter().product();
                cur = *src;
                (
                    kg::KernelRowSink::ScatterRows {
                        out_ty,
                        pool_rows: base_ty.shape[0],
                        slots_read,
                    },
                    Some(slot_rows),
                )
            }
            _ => {
                if locals[out_local.index()].dtype != DType::F32 {
                    return Err(site.refuse(Capability::DtypeLowering));
                }
                (
                    kg::KernelRowSink::Dense {
                        out_ty: poot_kernel_ir::Ty::F32,
                    },
                    None,
                )
            }
        };

        // 2. Optional post-rotary reshape (e.g. [1, Hkv, 1, D] -> [1, Hkv, D] for paged scatter).
        if let Some(RowStep::Reshape { input, .. }) = step_of(cur) {
            cur = *input;
        }
        let post_shape = locals[cur.index()].shape.clone();

        // 3. Optional half-split rotary embedding.
        let rotary = if let Some(RowStep::Rope {
            input,
            cos,
            sin,
            rot,
        }) = step_of(cur)
        {
            if cos.index() >= region.n_inputs || sin.index() >= region.n_inputs {
                return Err(site.refuse(Capability::RowRegionWithoutReduction));
            }
            let cos_read = bind_read(cos.index(), ArmReadKind::Float)?;
            let sin_read = bind_read(sin.index(), ArmReadKind::Float)?;
            cur = *input;
            Some(kg::KernelRowRotary {
                rot: *rot,
                cos_read,
                sin_read,
            })
        } else {
            None
        };

        // 4. Optional pre-rotary reshape (e.g. [1, 1, Hq, D] -> [1, Hq, 1, D] after q_norm).
        if let Some(RowStep::Reshape { input, .. }) = step_of(cur) {
            cur = *input;
        }

        // 5. Validate pre-post row geometry and collect this arm's pointwise/reduction subgraph.
        let val_ty = &locals[cur.index()];
        if val_ty.dtype != DType::F32 || val_ty.shape.len() < 2 {
            return Err(site.refuse(Capability::DtypeLowering));
        }
        let d = *val_ty.shape.last().expect("rank >= 2");
        if d == 0 || post_shape.last() != Some(&d) {
            return Err(site.refuse(Capability::RowRegionWithoutReduction));
        }
        match common_cols {
            Some(cols) if cols != d => {
                return Err(site.refuse(Capability::RowRegionWithoutReduction));
            }
            None => common_cols = Some(d),
            _ => {}
        }
        let row_shape = val_ty.shape.clone();
        let num_rows: usize = row_shape[..row_shape.len() - 1].iter().product();
        if num_rows == 0 || expected_sink_rows.is_some_and(|exp| exp != num_rows) {
            return Err(site.refuse(Capability::RowRegionWithoutReduction));
        }

        let mut needed = vec![false; region.steps.len()];
        let mut stack = Vec::new();
        if let Some(idx) = cur.index().checked_sub(region.n_inputs) {
            needed[idx] = true;
            stack.push(idx);
        }
        while let Some(idx) = stack.pop() {
            match &region.steps[idx] {
                RowStep::Pointwise { inputs, .. } => {
                    for operand in inputs {
                        if let FusedOperand::Local(id) = operand
                            && let Some(dep) = id.index().checked_sub(region.n_inputs)
                            && !needed[dep]
                        {
                            needed[dep] = true;
                            stack.push(dep);
                        }
                    }
                }
                RowStep::Reduce { input, .. } => {
                    if let FusedOperand::Local(id) = input
                        && let Some(dep) = id.index().checked_sub(region.n_inputs)
                        && !needed[dep]
                    {
                        needed[dep] = true;
                        stack.push(dep);
                    }
                }
                RowStep::Reshape { .. }
                | RowStep::Rope { .. }
                | RowStep::WriteSlice { .. }
                | RowStep::ScatterRows { .. } => {
                    return Err(site.refuse(Capability::RowRegionWithoutReduction));
                }
            }
        }

        let mut step_remap: Vec<Option<kg::StepId>> = vec![None; region.steps.len()];
        let mut arm_steps: Vec<kg::RowOp> = Vec::new();
        for (j, step) in region.steps.iter().enumerate() {
            if !needed[j] {
                continue;
            }
            let map_op_input =
                |o: &FusedOperand,
                 bind_read: &mut dyn FnMut(usize, ArmReadKind) -> Result<kg::LeafId, PlanError>|
                 -> Result<kg::FusedInput, PlanError> {
                    match o {
                        FusedOperand::Local(id) if id.index() < region.n_inputs => Ok(
                            kg::FusedInput::Leaf(bind_read(id.index(), ArmReadKind::Float)?),
                        ),
                        FusedOperand::Local(id) => {
                            let mapped =
                                step_remap[id.index() - region.n_inputs].ok_or_else(|| {
                                    site.refuse(Capability::RowRegionWithoutReduction)
                                })?;
                            Ok(kg::FusedInput::Step(mapped))
                        }
                        FusedOperand::Lit(Scalar::F32(v)) => Ok(kg::FusedInput::Lit(*v)),
                        FusedOperand::Lit(Scalar::I32(v)) => Ok(kg::FusedInput::Lit(*v as f32)),
                        FusedOperand::PackLane { .. } => Err(site.refuse(Capability::FusedStep(
                            crate::refusal::FusedStepGap::PackedLaneInFloatRegion,
                        ))),
                    }
                };
            let mapped_step = match step {
                RowStep::Pointwise { op, inputs } => {
                    check_widening_step(site, *op, inputs, |id| id.index() < region.n_inputs)?;
                    let k_op = map_fused_op(site, *op)?;
                    let k_inputs = inputs
                        .iter()
                        .map(|o| map_op_input(o, &mut bind_read))
                        .collect::<Result<Vec<_>, _>>()?;
                    kg::RowOp::Pointwise {
                        op: k_op,
                        inputs: k_inputs,
                    }
                }
                RowStep::Reduce { op, input } => kg::RowOp::Reduce {
                    op: match op {
                        RedOp::Sum => kg::RowReduce::Sum,
                        RedOp::Max => kg::RowReduce::Max,
                    },
                    input: map_op_input(input, &mut bind_read)?,
                },
                RowStep::Reshape { .. }
                | RowStep::Rope { .. }
                | RowStep::WriteSlice { .. }
                | RowStep::ScatterRows { .. } => {
                    unreachable!("rejected above during reachability walk")
                }
            };
            step_remap[j] = Some(kg::StepId::new(arm_steps.len()));
            arm_steps.push(mapped_step);
        }

        let value = if cur.index() < region.n_inputs {
            kg::RowValue::Leaf(bind_read(cur.index(), ArmReadKind::Float)?)
        } else {
            let mapped = step_remap[cur.index() - region.n_inputs]
                .ok_or_else(|| site.refuse(Capability::RowRegionWithoutReduction))?;
            kg::RowValue::Step(mapped)
        };

        arms.push(kg::RowArmSpec {
            row_shape,
            num_rows,
            steps: arm_steps,
            value,
            post_shape,
            rotary,
            sink,
        });
    }

    let n_cols = common_cols.ok_or_else(|| site.refuse(Capability::RowRegionWithoutReduction))?;
    let wg_limit = (caps.max_workgroup_size[0] as usize)
        .min(caps.max_workgroup_invocations as usize)
        .max(1);
    let desired_w = n_cols.next_power_of_two().clamp(32, 256).min(wg_limit);
    let width = 1usize << (usize::BITS - 1 - desired_w.leading_zeros());
    let support = poot_codegen::capability(backend.into());
    let collective = poot_kernel_ir::COLLECTIVE_LANES as usize;
    let subgroup_reduce = matches!(
        caps.subgroup,
        poot_target::Queried::Known(poot_target::SubgroupSupport::Present { min_size, max_size })
            if support.subgroup_shuffle
                && min_size >= poot_kernel_ir::COLLECTIVE_LANES
                && (max_size as usize).is_power_of_two()
                && width >= (max_size as usize).max(collective)
                && width <= collective * collective
                && width.is_power_of_two()
    );

    let spec = kg::RowArmsSpec {
        n_cols,
        n_reads: reads.len(),
        read_storage,
        read_views,
        arms,
        width,
        subgroup_reduce,
    };
    let dispatch = Planned::generated_dispatch(
        site,
        KernelRequest::Row(RowSpec::FusedArms(spec)),
        backend,
        caps,
    )?;
    let binding = Binding::new(reads, Sink::Out).with_side_writes(region.side_outputs.len());
    Planned::split(vec![dispatch.bound(binding)])
}
