//! Planning for [`OpKind::SiblingContraction`] (`ContractionSpec::SiblingGemv`, POOT-1756).

use super::gemv_geometry::{
    GemvSite, NO_GEOMETRY, build_gemv_prologue, dense_sibling_combined_launch,
    dense_sibling_separate_launch, packed_sibling_combined_geometry,
    packed_sibling_separate_geometry,
};
use super::{
    Atom, Capability, ContractionHead, ContractionSpec, DType, Eqn, KernelRequest, OpKind,
    PlanError, Planned, ValueId, kg, matmul,
};
use crate::device_validation::ResourceRefusal;
use crate::packed_block_float::{
    PACKED_LOWERING, PackedKernelOpKind, admit_packed, check_source_addressable,
};
use crate::planner::{GraphTables, PlanCtx, StorageDtypes, finalize};
use crate::predicates::LayoutDemand;
use crate::storage_analysis::dense_contraction_weight_storage;
use crate::types::{StorageKind, ValueStorage};
use poot_graph_ir::{
    ActivationQuant, OperandPrecision, SiblingKind, SiblingOutput, q8_1_row_words,
};
use poot_target::{Backend, DeviceCaps};

/// Layout demand for [`OpKind::SiblingContraction`]:
/// - prologue F32 leaves read through arbitrary views;
/// - operand 0 (`activation`) of an exact `PackedIndexed` `Combined` sibling contraction admits a
///   2-D stride-0 broadcast view (`strides == [0, 1]`, `offset == 0`);
/// - all other operands read flat.
pub(super) fn layout_demand(
    g: GraphTables<'_>,
    eqn: &Eqn,
    position: usize,
    value: ValueId,
) -> LayoutDemand {
    match &eqn.op {
        OpKind::SiblingContraction {
            prologue: Some(pro),
            ..
        } if position < pro.n_inputs && g.aval(value).dtype == DType::F32 => LayoutDemand::Any,
        OpKind::SiblingContraction {
            kind: SiblingKind::PackedIndexed { .. },
            prologue: None,
            output: SiblingOutput::Combined { .. },
            precision: OperandPrecision::Exact,
        } if position == 0 => LayoutDemand::RowBroadcastOrDense,
        _ => LayoutDemand::Dense,
    }
}

/// `SiblingContraction` produces F32 outputs and reads no E4M3FN value.
pub(super) fn admits_dtypes(dtypes: StorageDtypes) -> Result<(), Capability> {
    dtypes.refuse_unwired()
}

/// Plan one [`OpKind::SiblingContraction`] equation onto [`ContractionSpec::SiblingGemv`].
pub(super) fn plan(
    ctx: &PlanCtx<'_>,
    backend: Backend,
    caps: &DeviceCaps,
) -> Result<Planned, PlanError> {
    let PlanCtx {
        g,
        eqn,
        out_shape,
        out_numel,
        ..
    } = *ctx;
    let site = ctx.site(backend);
    let OpKind::SiblingContraction {
        kind,
        prologue,
        output,
        precision,
    } = &eqn.op
    else {
        unreachable!("sibling::plan is called only for sibling_ops!()");
    };
    if matches!(
        precision,
        OperandPrecision::QuantizedActivation(ActivationQuant::Q8_1)
    ) {
        if prologue.is_some() {
            return Err(site.refuse(Capability::DtypeLowering));
        }
        return plan_q8_1(ctx, kind, output, backend, caps);
    }
    if !precision.is_exact() {
        return Err(site.refuse(Capability::DtypeLowering));
    }
    let is_indexed = matches!(kind, SiblingKind::PackedIndexed { .. });
    if is_indexed && prologue.is_some() {
        return Err(site.refuse(Capability::DtypeLowering));
    }
    if is_indexed && matches!(output, SiblingOutput::Separate { .. }) {
        return Err(
            site.refuse(Capability::KernelGen(kg::KernelGenError::Unsupported {
                request: "sibling_gemv",
                reason: "indexed packed sibling contractions support Combined mode only",
            })),
        );
    }
    let Some(&n_0) = out_shape.last() else {
        return Err(site.refuse(Capability::DtypeLowering));
    };
    let m_rows = if is_indexed {
        if out_shape.len() != 2 || n_0 == 0 || out_shape[0] == 0 {
            return Err(
                site.refuse(Capability::KernelGen(kg::KernelGenError::Unsupported {
                    request: "sibling_gemv",
                    reason: "an indexed packed sibling contraction requires rank-2 [M, N] output",
                })),
            );
        }
        out_shape[0]
    } else {
        if out_shape.len() < 2 || n_0 == 0 || out_numel != n_0 {
            return Err(
                site.refuse(Capability::KernelGen(kg::KernelGenError::Unsupported {
                    request: "sibling_gemv",
                    reason: "a sibling contraction lowers only M == 1 decode Gemv shapes",
                })),
            );
        }
        1
    };
    let pro_ops = ContractionHead::prologue_operands(prologue.as_deref());
    let siblings = output.siblings();
    let head_ops = kind.head_operands_with_prologue(siblings, prologue.as_deref());
    let (k, act_max_len, broadcast_activation) = match prologue.as_deref() {
        Some(pro) => {
            let k = match kind {
                SiblingKind::Dense { .. } => {
                    let Some(Atom::Value(w0)) = eqn.inputs.get(pro_ops) else {
                        return Err(site.refuse(Capability::DtypeLowering));
                    };
                    let &[_, k] = g.aval(*w0).shape.as_slice() else {
                        return Err(site.refuse(Capability::DtypeLowering));
                    };
                    k
                }
                SiblingKind::Packed { descriptors }
                | SiblingKind::PackedIndexed { descriptors, .. } => descriptors
                    .first()
                    .map(|d| d.shape()[1])
                    .ok_or_else(|| site.refuse(Capability::DtypeLowering))?,
            };
            if k == 0 {
                return Err(site.refuse(Capability::DtypeLowering));
            }
            let max_pro_leaf: u64 = eqn
                .inputs
                .iter()
                .take(pro.n_inputs)
                .filter_map(|atom| match atom {
                    Atom::Value(id) => Some(
                        g.aval(*id)
                            .shape
                            .iter()
                            .map(|&d| d as u64)
                            .fold(1u64, u64::saturating_mul),
                    ),
                    Atom::Lit(_) => None,
                })
                .max()
                .unwrap_or(k as u64);
            (k, max_pro_leaf.max(k as u64), false)
        }
        None => {
            let Some(Atom::Value(activation)) = eqn.inputs.first() else {
                return Err(site.refuse(Capability::DtypeLowering));
            };
            let act_aval = g.aval(*activation);
            if act_aval.dtype != DType::F32 {
                return Err(site.refuse(Capability::DtypeLowering));
            }
            let Some(&k) = act_aval.shape.last() else {
                return Err(site.refuse(Capability::DtypeLowering));
            };
            let act_numel = act_aval
                .shape
                .iter()
                .copied()
                .try_fold(1usize, usize::checked_mul)
                .ok_or_else(|| {
                    site.refuse(Capability::ElementCountOverflow {
                        shape: act_aval.shape.clone(),
                    })
                })?;
            if is_indexed {
                if act_aval.shape.as_slice() != [m_rows, k] || k == 0 {
                    return Err(
                        site.refuse(Capability::KernelGen(kg::KernelGenError::Unsupported {
                            request: "sibling_gemv",
                            reason: "an indexed packed sibling contraction requires rank-2 [M, K] activation",
                        })),
                    );
                }
            } else if act_aval.shape.len() < 2 || k == 0 || act_numel != k {
                return Err(
                    site.refuse(Capability::KernelGen(kg::KernelGenError::Unsupported {
                        request: "sibling_gemv",
                        reason: "a sibling contraction requires an M == 1 activation vector",
                    })),
                );
            }
            let broadcast = is_indexed
                && m_rows > 1
                && ctx
                    .views
                    .get(activation)
                    .is_some_and(|view| view.layout.strides.first().copied() == Some(0));
            let act_len = if broadcast {
                k as u64
            } else {
                act_numel as u64
            };
            (k, act_len, broadcast)
        }
    };

    let (weights, ns, weight_max_len): (kg::SiblingGemvWeights, Vec<usize>, u64) = match kind {
        SiblingKind::Dense { weight: dtype } => {
            let storage_kind = match dtype {
                DType::BF16 => StorageKind::Bf16Packed,
                other => dense_contraction_weight_storage(*other)
                    .ok_or_else(|| site.refuse(Capability::DtypeLowering))?,
            };
            let storage = ValueStorage::new(storage_kind).buffer_storage();
            let mut ns = Vec::with_capacity(siblings);
            let mut max_len = 0u64;
            for s in 0..siblings {
                let Some(Atom::Value(w_id)) = eqn.inputs.get(pro_ops + s) else {
                    return Err(site.refuse(Capability::DtypeLowering));
                };
                let &[n_s, k_s] = g.aval(*w_id).shape.as_slice() else {
                    return Err(site.refuse(Capability::DtypeLowering));
                };
                if n_s == 0 || k_s != k {
                    return Err(site.refuse(Capability::DtypeLowering));
                }
                ns.push(n_s);
                max_len = max_len.max((n_s as u64).saturating_mul(k_s as u64));
            }
            (kg::SiblingGemvWeights::Dense(storage), ns, max_len)
        }
        SiblingKind::Packed { descriptors } => {
            if descriptors.len() != siblings {
                return Err(site.refuse(Capability::DtypeLowering));
            }
            let mut shared_format = None;
            let mut ns = Vec::with_capacity(siblings);
            let mut max_len = 0u64;
            for descriptor in descriptors {
                let format = admit_packed(
                    PACKED_LOWERING,
                    *descriptor,
                    PackedKernelOpKind::Contraction,
                    caps,
                )
                .map_err(|missing| site.refuse(missing))?;
                check_source_addressable(*descriptor, backend)
                    .map_err(|missing| site.refuse(missing))?;
                if let Some(prev) = shared_format
                    && prev != format
                {
                    return Err(site.refuse(Capability::DtypeLowering));
                }
                shared_format = Some(format);
                let [n_s, k_s] = descriptor.shape();
                if n_s == 0 || k_s != k {
                    return Err(site.refuse(Capability::DtypeLowering));
                }
                ns.push(n_s);
                for role in descriptor.sources() {
                    max_len = max_len.max(descriptor.slab_words(role) as u64 + 1);
                }
            }
            let format = shared_format.ok_or_else(|| site.refuse(Capability::DtypeLowering))?;
            (kg::SiblingGemvWeights::Packed(format), ns, max_len)
        }
        SiblingKind::PackedIndexed {
            descriptors,
            experts,
        } => {
            if descriptors.len() != siblings || *experts == 0 {
                return Err(site.refuse(Capability::DtypeLowering));
            }
            let ids_pos = kind
                .ids_operand_with_prologue(siblings, prologue.as_deref())
                .ok_or_else(|| site.refuse(Capability::DtypeLowering))?;
            let Some(Atom::Value(ids_val)) = eqn.inputs.get(ids_pos) else {
                return Err(site.refuse(Capability::IndexOperand));
            };
            let ids_aval = g.aval(*ids_val);
            if ids_aval.dtype != DType::I32 || ids_aval.shape.as_slice() != [m_rows] {
                return Err(site.refuse(Capability::IndexOperand));
            }
            let mut shared_format = None;
            let mut ns = Vec::with_capacity(siblings);
            let mut max_len = 0u64;
            for descriptor in descriptors {
                let format = admit_packed(
                    PACKED_LOWERING,
                    *descriptor,
                    PackedKernelOpKind::Contraction,
                    caps,
                )
                .map_err(|missing| site.refuse(missing))?;
                if *experts > descriptor.max_stack_experts(backend.max_word_offset()) {
                    return Err(site.refuse(Capability::DispatchSizeOverflow));
                }
                if let Some(prev) = shared_format
                    && prev != format
                {
                    return Err(site.refuse(Capability::DtypeLowering));
                }
                shared_format = Some(format);
                let [n_s, k_s] = descriptor.shape();
                if n_s == 0 || k_s != k {
                    return Err(site.refuse(Capability::DtypeLowering));
                }
                ns.push(n_s);
                for role in descriptor.sources() {
                    max_len = max_len.max(
                        (descriptor.slab_words(role) as u64)
                            .saturating_mul(*experts as u64)
                            .saturating_add(1),
                    );
                }
            }
            let format = shared_format.ok_or_else(|| site.refuse(Capability::DtypeLowering))?;
            (
                kg::SiblingGemvWeights::PackedIndexed {
                    format,
                    experts: *experts,
                    m: m_rows,
                    broadcast_activation,
                },
                ns,
                max_len,
            )
        }
    };

    let (schedule, mode) = match output {
        SiblingOutput::Separate { epilogues } => {
            let launch = match weights {
                kg::SiblingGemvWeights::Dense(storage) => {
                    dense_sibling_separate_launch(
                        &ns,
                        k,
                        storage,
                        site.gemv_cols_pin(),
                        backend,
                        caps,
                    )
                    .ok_or_else(|| site.refuse(Capability::KernelGen(NO_GEOMETRY)))?
                    .0
                }
                kg::SiblingGemvWeights::Packed(format) => {
                    packed_sibling_separate_geometry(
                        site.packed_gemv_pin(),
                        &ns,
                        k,
                        format,
                        backend,
                        caps,
                    )
                    .map_err(|error| site.refuse(Capability::KernelGen(error)))?
                    .ok_or_else(|| site.refuse(Capability::KernelGen(NO_GEOMETRY)))?
                    .0
                }
                kg::SiblingGemvWeights::PackedIndexed { .. } => {
                    unreachable!("PackedIndexed Separate is refused above")
                }
            };
            let mut kg_epilogues = Vec::with_capacity(siblings);
            for (s, epilogue) in epilogues.iter().enumerate() {
                let built = match epilogue {
                    None => None,
                    Some(region) => {
                        let mut sib_out_shape = out_shape.to_vec();
                        if let Some(last) = sib_out_shape.last_mut() {
                            *last = ns[s];
                        }
                        let leaf_range = output.separate_extra_range(head_ops, s).unwrap_or(0..0);
                        Some(matmul::epilogue_of_slice(
                            site,
                            ctx,
                            region,
                            matmul::EpilogueSlice {
                                n_heads: 1,
                                out_shape: &sib_out_shape,
                                odt: DType::F32,
                                leaf_range,
                                stores_narrow: poot_target::TwoByteFloats::NONE,
                            },
                        )?)
                    }
                };
                kg_epilogues.push(built);
            }
            (
                launch.schedule(backend, k),
                kg::SiblingGemvMode::Separate {
                    ns: ns.clone(),
                    epilogues: kg_epilogues,
                },
            )
        }
        SiblingOutput::Combined { siblings, region } => {
            if ns.iter().any(|&n_s| n_s != n_0) {
                return Err(site.refuse(Capability::DtypeLowering));
            }
            let outputs = m_rows
                .checked_mul(n_0)
                .ok_or_else(|| site.refuse(Capability::DispatchSizeOverflow))?;
            let launch = match weights {
                kg::SiblingGemvWeights::Dense(storage) => dense_sibling_combined_launch(
                    n_0,
                    k,
                    storage,
                    *siblings,
                    site.gemv_cols_pin(),
                    backend,
                    caps,
                )
                .ok_or_else(|| site.refuse(Capability::KernelGen(NO_GEOMETRY)))?,
                kg::SiblingGemvWeights::Packed(format)
                | kg::SiblingGemvWeights::PackedIndexed { format, .. } => {
                    packed_sibling_combined_geometry(
                        site.packed_gemv_pin(),
                        GemvSite {
                            outputs,
                            out_per_block: n_0,
                            k,
                            workgroup_limit: Some(caps.max_grid[0] as usize),
                        },
                        format,
                        *siblings,
                        backend,
                        caps,
                    )
                    .map_err(|error| site.refuse(Capability::KernelGen(error)))?
                    .ok_or_else(|| site.refuse(Capability::KernelGen(NO_GEOMETRY)))?
                    .0
                }
            };
            let kg_epilogue = matmul::epilogue_of_slice(
                site,
                ctx,
                region,
                matmul::EpilogueSlice {
                    n_heads: *siblings,
                    out_shape,
                    odt: DType::F32,
                    leaf_range: head_ops..eqn.inputs.len(),
                    stores_narrow: poot_target::TwoByteFloats::NONE,
                },
            )?;
            (
                launch.schedule(backend, k),
                kg::SiblingGemvMode::Combined {
                    siblings: *siblings,
                    n: n_0,
                    epilogue: kg_epilogue,
                },
            )
        }
    };

    let kg_prologue = match (prologue.as_deref(), schedule) {
        (Some(pro), kg::Schedule::Gemv { width, .. }) => Some(Box::new(build_gemv_prologue(
            site,
            ctx,
            pro,
            k,
            width as usize,
            backend,
            caps,
        )?)),
        (Some(_), _) => return Err(site.refuse(Capability::DtypeLowering)),
        (None, _) => None,
    };

    let spec = kg::SiblingGemvSpec {
        weights,
        mode,
        schedule,
        k,
        prologue: kg_prologue,
    };
    let extra_max_len: u64 = eqn
        .inputs
        .iter()
        .skip(head_ops)
        .filter_map(|atom| match atom {
            Atom::Value(id) => Some(
                g.aval(*id)
                    .shape
                    .iter()
                    .map(|&d| d as u64)
                    .fold(1u64, u64::saturating_mul),
            ),
            Atom::Lit(_) => None,
        })
        .max()
        .unwrap_or(0);
    let out_max_len: u64 = ns
        .iter()
        .map(|&n| (m_rows as u64).saturating_mul(n as u64))
        .max()
        .unwrap_or(0);
    let meta_len = spec.metadata().len() as u64;
    let longest = [
        act_max_len,
        m_rows as u64,
        weight_max_len,
        extra_max_len,
        out_max_len,
        meta_len,
    ]
    .into_iter()
    .max()
    .unwrap_or(0);

    Planned::generated_bounded(
        site,
        KernelRequest::Contraction(ContractionSpec::SiblingGemv(spec)),
        backend,
        caps,
        longest,
    )
}

/// Plan `OpKind::SiblingContraction` with `OperandPrecision::QuantizedActivation(Q8_1)`.
fn plan_q8_1(
    ctx: &PlanCtx<'_>,
    kind: &SiblingKind,
    output: &SiblingOutput,
    backend: Backend,
    caps: &DeviceCaps,
) -> Result<Planned, PlanError> {
    let PlanCtx {
        g,
        eqn,
        out_shape,
        out_numel,
        ..
    } = *ctx;
    let site = ctx.site(backend);
    let SiblingKind::Packed { descriptors } = kind else {
        return Err(site.refuse(Capability::DtypeLowering));
    };
    let siblings = output.siblings();
    if descriptors.len() != siblings {
        return Err(site.refuse(Capability::DtypeLowering));
    }
    let Some(&n_0) = out_shape.last() else {
        return Err(site.refuse(Capability::DtypeLowering));
    };
    if out_shape.len() < 2 || n_0 == 0 || out_numel != n_0 {
        return Err(site.refuse(Capability::DtypeLowering));
    }
    let Some(Atom::Value(activation)) = eqn.inputs.first() else {
        return Err(site.refuse(Capability::DtypeLowering));
    };
    let act_aval = g.aval(*activation);
    if act_aval.dtype != DType::I32 || act_aval.shape.len() < 2 {
        return Err(site.refuse(Capability::DtypeLowering));
    }
    let [_, k] = descriptors[0].shape();
    let expected_w_row = q8_1_row_words(k);
    let act_numel: usize = act_aval.shape.iter().product();
    if act_aval.shape.last().copied() != Some(expected_w_row) || act_numel != expected_w_row {
        return Err(site.refuse(Capability::DtypeLowering));
    }
    if !caps.shader_features.integer_dot_product {
        return Err(site.refuse(Capability::KernelResources(
            ResourceRefusal::IntegerDotUnavailable,
        )));
    }
    let mut shared_format = None;
    let mut ns = Vec::with_capacity(siblings);
    let mut max_len = expected_w_row as u64;
    for descriptor in descriptors {
        let format = admit_packed(
            PACKED_LOWERING,
            *descriptor,
            PackedKernelOpKind::Contraction,
            caps,
        )
        .map_err(|missing| site.refuse(missing))?;
        check_source_addressable(*descriptor, backend).map_err(|missing| site.refuse(missing))?;
        if !kg::Q8_1Shape::is_eligible(format, k) {
            return Err(site.refuse(Capability::DtypeLowering));
        }
        if let Some(prev) = shared_format
            && prev != format
        {
            return Err(site.refuse(Capability::DtypeLowering));
        }
        shared_format = Some(format);
        let [n_s, k_s] = descriptor.shape();
        if n_s == 0 || k_s != k {
            return Err(site.refuse(Capability::DtypeLowering));
        }
        ns.push(n_s);
        for role in descriptor.sources() {
            max_len = max_len.max(descriptor.slab_words(role) as u64 + 1);
        }
    }
    let format = shared_format.ok_or_else(|| site.refuse(Capability::DtypeLowering))?;
    let head_ops = kind.head_operands(siblings);
    let (mode, grid, meta) = match output {
        SiblingOutput::Separate { epilogues } => {
            let (grid, meta) = kg::SiblingQ8_1Spec::separate_launch(&ns, k)
                .ok_or_else(|| site.refuse(Capability::DispatchSizeOverflow))?;
            let mut kg_epilogues = Vec::with_capacity(siblings);
            for (s, epilogue) in epilogues.iter().enumerate() {
                let built = match epilogue {
                    None => None,
                    Some(region) => {
                        let mut sib_out_shape = out_shape.to_vec();
                        if let Some(last) = sib_out_shape.last_mut() {
                            *last = ns[s];
                        }
                        let leaf_range = output.separate_extra_range(head_ops, s).unwrap_or(0..0);
                        Some(matmul::epilogue_of_slice(
                            site,
                            ctx,
                            region,
                            matmul::EpilogueSlice {
                                n_heads: 1,
                                out_shape: &sib_out_shape,
                                odt: DType::F32,
                                leaf_range,
                                stores_narrow: poot_target::TwoByteFloats::NONE,
                            },
                        )?)
                    }
                };
                kg_epilogues.push(built);
            }
            (
                kg::SiblingGemvMode::Separate {
                    ns: ns.clone(),
                    epilogues: kg_epilogues,
                },
                grid,
                meta,
            )
        }
        SiblingOutput::Combined { siblings, region } => {
            if ns.iter().any(|&n_s| n_s != n_0) {
                return Err(site.refuse(Capability::DtypeLowering));
            }
            let (grid, meta) = kg::SiblingQ8_1Spec::combined_launch(n_0, k)
                .ok_or_else(|| site.refuse(Capability::DispatchSizeOverflow))?;
            let kg_epilogue = matmul::epilogue_of_slice(
                site,
                ctx,
                region,
                matmul::EpilogueSlice {
                    n_heads: *siblings,
                    out_shape,
                    odt: DType::F32,
                    leaf_range: head_ops..eqn.inputs.len(),
                    stores_narrow: poot_target::TwoByteFloats::NONE,
                },
            )?;
            (
                kg::SiblingGemvMode::Combined {
                    siblings: *siblings,
                    n: n_0,
                    epilogue: kg_epilogue,
                },
                grid,
                meta,
            )
        }
    };
    let out_max_len = ns.iter().map(|&n| n as u64).max().unwrap_or(0);
    let longest = max_len.max(out_max_len).max(meta.len() as u64);
    let mut planned = Planned::generated_bounded(
        site,
        KernelRequest::Contraction(ContractionSpec::SiblingQ8_1(kg::SiblingQ8_1Spec {
            format,
            mode,
            k,
            grid,
            meta,
        })),
        backend,
        caps,
        longest,
    )?;
    finalize(&mut planned, ctx, backend, caps)?;
    Ok(planned)
}
