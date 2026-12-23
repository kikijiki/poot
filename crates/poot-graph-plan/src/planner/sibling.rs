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
    ActivationQuant, ExpertGrouping, ExpertRows, FragmentDtype, OperandPrecision, SiblingKind,
    SiblingOutput, q8_1_row_words,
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
            kind:
                SiblingKind::PackedIndexed {
                    rows: ExpertRows::PerRow,
                    ..
                },
            prologue: None,
            output: SiblingOutput::Combined { .. },
            precision: OperandPrecision::Exact,
        } if position == 0 => LayoutDemand::RowBroadcastOrDense,
        _ => LayoutDemand::Dense,
    }
}

/// `SiblingContraction` produces `F32` outputs (or a narrowed two-byte float when sibling `0`'s
/// separate epilogue or a grouped-indexed combined epilogue narrows its output) and reads no
/// `E4M3FN` value.
pub(super) fn admits_dtypes(op: &OpKind, dtypes: StorageDtypes) -> Result<(), Capability> {
    match op {
        OpKind::SiblingContraction {
            prologue: None,
            output: SiblingOutput::Separate { epilogues },
            ..
        } if epilogues
            .first()
            .and_then(|ep| ep.as_ref()?.narrowed_output())
            == Some(dtypes.out)
            && !dtypes.touches_e4m3fn() =>
        {
            Ok(())
        }
        OpKind::SiblingContraction {
            kind: SiblingKind::PackedIndexed { rows, .. },
            prologue: None,
            output: SiblingOutput::Combined { region, .. },
            ..
        } if rows.grouped_block().is_some()
            && region.narrowed_output() == Some(dtypes.out)
            && !dtypes.touches_e4m3fn() =>
        {
            Ok(())
        }
        _ => dtypes.refuse_unwired(),
    }
}

/// Plan one [`OpKind::SiblingContraction`] equation onto [`ContractionSpec::SiblingGemv`],
/// [`ContractionSpec::SiblingQ8_1`], or [`ContractionSpec::SiblingTiled`].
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
    let is_indexed = matches!(kind, SiblingKind::PackedIndexed { .. });
    let is_grouped_indexed = matches!(
        kind,
        SiblingKind::PackedIndexed { rows, .. } if rows.grouped_block().is_some()
    );
    let Some(&n_0) = out_shape.last() else {
        return Err(site.refuse(Capability::DtypeLowering));
    };
    let is_tiled_candidate = prologue.is_none()
        && (is_grouped_indexed
            || (!is_indexed
                && matches!(output, SiblingOutput::Separate { .. })
                && (!precision.is_exact()
                    || (out_shape.len() >= 2 && n_0 > 0 && out_numel > n_0))));
    if is_tiled_candidate {
        return plan_tiled(ctx, kind, output, *precision, backend, caps);
    }
    if !precision.is_exact() {
        return Err(site.refuse(Capability::DtypeLowering));
    }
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
            rows,
        } => {
            if !matches!(rows, ExpertRows::PerRow) {
                return Err(site.refuse(Capability::DtypeLowering));
            }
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

/// Plan an `M > 1` (or narrowed, or grouped `PackedIndexed`) `OpKind::SiblingContraction` (`prologue: None`)
/// onto [`ContractionSpec::SiblingTiled`], honouring `WatchdogBudget` tile-range chunking and
/// `TwoByteFloats` narrow storage across both `SiblingOutput::Separate` and `SiblingOutput::Combined`.
fn plan_tiled(
    ctx: &PlanCtx<'_>,
    kind: &SiblingKind,
    output: &SiblingOutput,
    precision: OperandPrecision,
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
    let overflow = || site.refuse(Capability::DispatchSizeOverflow);
    let siblings = output.siblings();
    let Some(&n_0) = out_shape.last() else {
        return Err(site.refuse(Capability::DtypeLowering));
    };
    if out_shape.len() < 2 || n_0 == 0 || out_numel == 0 || !out_numel.is_multiple_of(n_0) {
        return Err(site.refuse(Capability::DtypeLowering));
    }
    let m_rows = out_numel / n_0;
    if matches!(kind, SiblingKind::PackedIndexed { .. }) && out_shape.len() != 2 {
        return Err(site.refuse(Capability::DtypeLowering));
    }
    let Some(Atom::Value(activation)) = eqn.inputs.first() else {
        return Err(site.refuse(Capability::DtypeLowering));
    };
    let act_aval = g.aval(*activation);
    let activation_stored = match act_aval.dtype {
        DType::BF16 if caps.two_byte_floats.bf16 => Some(FragmentDtype::Bf16),
        DType::F16 if caps.two_byte_floats.f16 => Some(FragmentDtype::F16),
        DType::BF16 | DType::F16 => return Err(site.refuse(Capability::DtypeLowering)),
        DType::F32 => None,
        _ => return Err(site.refuse(Capability::DtypeLowering)),
    };
    if activation_stored.is_some() && precision.fragment_dtype() != activation_stored {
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
    let row_divisor = match kind {
        SiblingKind::PackedIndexed { rows, .. } => rows.row_divisor(),
        SiblingKind::Dense { .. } | SiblingKind::Packed { .. } => 1,
    };
    if row_divisor == 0 || !m_rows.is_multiple_of(row_divisor) {
        return Err(site.refuse(Capability::DtypeLowering));
    }
    let expected_act_rows = m_rows / row_divisor;
    if matches!(kind, SiblingKind::PackedIndexed { .. }) && act_aval.shape.len() != 2 {
        return Err(site.refuse(Capability::DtypeLowering));
    }
    if act_aval.shape.len() < 2 || k == 0 || act_numel != expected_act_rows.saturating_mul(k) {
        return Err(site.refuse(Capability::DtypeLowering));
    }

    type IndexedTiledFacts = (usize, usize, u64, Vec<u32>);
    let (weights, ns, weight_max_len, indexed_facts): (
        kg::SiblingTiledWeights,
        Vec<usize>,
        u64,
        Option<IndexedTiledFacts>,
    ) = match kind {
        SiblingKind::Dense { weight: dtype } => {
            if matches!(output, SiblingOutput::Combined { .. }) {
                return Err(site.refuse(Capability::DtypeLowering));
            }
            let storage_kind = match dtype {
                DType::BF16 => StorageKind::Bf16Packed,
                other => dense_contraction_weight_storage(*other)
                    .ok_or_else(|| site.refuse(Capability::DtypeLowering))?,
            };
            let storage = ValueStorage::new(storage_kind).buffer_storage();
            let mut ns = Vec::with_capacity(siblings);
            let mut max_len = 0u64;
            for s in 0..siblings {
                let Some(Atom::Value(w_id)) = eqn.inputs.get(1 + s) else {
                    return Err(site.refuse(Capability::DtypeLowering));
                };
                let &[n_s, k_s] = g.aval(*w_id).shape.as_slice() else {
                    return Err(site.refuse(Capability::DtypeLowering));
                };
                if n_s == 0 || k_s != k {
                    return Err(site.refuse(Capability::DtypeLowering));
                }
                ns.push(n_s);
                let elems = (n_s as u64).saturating_mul(k_s as u64);
                let bound_len = if storage == poot_target::BufferStorage::bf16_packed()
                    || storage == poot_target::BufferStorage::f16_packed()
                {
                    elems.div_ceil(2)
                } else {
                    elems
                };
                max_len = max_len.max(bound_len);
            }
            (kg::SiblingTiledWeights::Dense(storage), ns, max_len, None)
        }
        SiblingKind::Packed { descriptors } => {
            if matches!(output, SiblingOutput::Combined { .. }) || descriptors.len() != siblings {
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
            (kg::SiblingTiledWeights::Packed(format), ns, max_len, None)
        }
        SiblingKind::PackedIndexed {
            descriptors,
            experts,
            rows,
        } => {
            if descriptors.len() != siblings || *experts == 0 {
                return Err(site.refuse(Capability::DtypeLowering));
            }
            let Some(block) = rows.grouped_block() else {
                return Err(site.refuse(Capability::UngroupedExpertRows));
            };
            let ids_pos = kind
                .ids_operand(siblings)
                .ok_or_else(|| site.refuse(Capability::IndexOperand))?;
            let Some(Atom::Value(groups_val)) = eqn.inputs.get(ids_pos) else {
                return Err(site.refuse(Capability::IndexOperand));
            };
            let groups_aval = g.aval(*groups_val);
            let grouping = ExpertGrouping {
                rows: m_rows,
                experts: *experts,
                block,
            };
            if groups_aval.dtype != DType::I32 || groups_aval.shape.as_slice() != [grouping.len()] {
                return Err(site.refuse(Capability::IndexOperand));
            }
            let mut shared_format = None;
            let mut ns = Vec::with_capacity(siblings);
            let mut max_len = grouping.len() as u64;
            let mut slab_words = Vec::new();
            for descriptor in descriptors {
                let format = admit_packed(
                    PACKED_LOWERING,
                    *descriptor,
                    PackedKernelOpKind::Contraction,
                    caps,
                )
                .map_err(|missing| site.refuse(missing))?;
                if *experts > descriptor.max_stack_experts(backend.max_word_offset()) {
                    return Err(overflow());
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
                    let words = descriptor.slab_words(role);
                    slab_words.push(u32::try_from(words).map_err(|_| overflow())?);
                    max_len = max_len.max(
                        (words as u64)
                            .saturating_mul(*experts as u64)
                            .saturating_add(1),
                    );
                }
            }
            let format = shared_format.ok_or_else(|| site.refuse(Capability::DtypeLowering))?;
            (
                kg::SiblingTiledWeights::PackedIndexed {
                    format,
                    experts: *experts,
                    act_row_divisor: row_divisor,
                },
                ns,
                max_len,
                Some((block, *experts, grouping.len() as u64, slab_words)),
            )
        }
    };

    let tiled_rows = match &indexed_facts {
        Some((block, experts, _, _)) => kg::TiledRows::Grouped {
            groups: experts + 1,
            block: *block,
        },
        None => kg::TiledRows::Dense,
    };
    let head_ops = kind.head_operands(siblings);
    let mut sibling_caps = *caps;
    sibling_caps.async_global_to_lds = false;

    let (tiling, kg_epilogues, combined_ep) = match output {
        SiblingOutput::Separate { epilogues } => {
            let total_n = ns
                .iter()
                .try_fold(0usize, |acc, &n_s| acc.checked_add(n_s))
                .ok_or_else(overflow)?;
            let rep_shape = kg::TiledShape {
                blocks: 1,
                m_per_block: m_rows,
                out_per_block: total_n,
                k,
                layout: kg::WeightLayout::Nk,
                rows: tiled_rows,
                narrowed: precision.fragment_dtype(),
                weight: weights.staged(),
                activation_stored,
            };
            let tiling = if let Some(pin) = site.tiling_pin() {
                if !rep_shape.admits_tile_rows(pin.output_tile().0) {
                    return Err(site.refuse(Capability::GroupedTileRows {
                        block: match tiled_rows {
                            kg::TiledRows::Grouped { block, .. } => block,
                            kg::TiledRows::Dense => pin.output_tile().0,
                        },
                        tile_rows: pin.output_tile().0,
                    }));
                }
                if !pin.runs_over(rep_shape, &sibling_caps) {
                    return Err(site.refuse(Capability::PinnedTilingNotRunnable {
                        pinned: pin.schedule(),
                    }));
                }
                pin
            } else if let Some(tiling) =
                kg::RegisterTiling::sibling_tiling(rep_shape, &ns, caps, site.feasibility())
            {
                tiling
            } else if precision.fragment_dtype().is_some() {
                return Err(site.refuse(Capability::NoMatrixUnitSchedule));
            } else {
                return Err(site.refuse(Capability::NoTilingHoldsItsRegisters));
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
                                stores_narrow: caps.two_byte_floats,
                            },
                        )?)
                    }
                };
                kg_epilogues.push(built);
            }
            (tiling, kg_epilogues, None)
        }
        SiblingOutput::Combined {
            siblings: comb_sibs,
            region,
        } => {
            if ns.iter().any(|&n_s| n_s != n_0) {
                return Err(site.refuse(Capability::DtypeLowering));
            }
            let rep_shape = kg::TiledShape {
                blocks: 1,
                m_per_block: m_rows,
                out_per_block: n_0,
                k,
                layout: kg::WeightLayout::Nk,
                rows: tiled_rows,
                narrowed: precision.fragment_dtype(),
                weight: weights.staged(),
                activation_stored,
            };
            let tiling = if let Some(pin) = site.tiling_pin() {
                if !rep_shape.admits_tile_rows(pin.output_tile().0) {
                    return Err(site.refuse(Capability::GroupedTileRows {
                        block: match tiled_rows {
                            kg::TiledRows::Grouped { block, .. } => block,
                            kg::TiledRows::Dense => pin.output_tile().0,
                        },
                        tile_rows: pin.output_tile().0,
                    }));
                }
                if !pin.runs_over_combined(rep_shape, *comb_sibs, &sibling_caps) {
                    return Err(site.refuse(Capability::PinnedTilingNotRunnable {
                        pinned: pin.schedule(),
                    }));
                }
                pin
            } else if let Some(tiling) = kg::RegisterTiling::combined_sibling_tiling(
                rep_shape,
                *comb_sibs,
                caps,
                site.feasibility(),
            ) {
                tiling
            } else if precision.fragment_dtype().is_some() {
                return Err(site.refuse(Capability::NoMatrixUnitSchedule));
            } else {
                return Err(site.refuse(Capability::NoTilingHoldsItsRegisters));
            };
            let built_ep = matmul::epilogue_of_slice(
                site,
                ctx,
                region,
                matmul::EpilogueSlice {
                    n_heads: *comb_sibs,
                    out_shape,
                    odt: DType::F32,
                    leaf_range: head_ops..eqn.inputs.len(),
                    stores_narrow: caps.two_byte_floats,
                },
            )?;
            (tiling, Vec::new(), Some(built_ep))
        }
    };

    let (tile_rows, tile_cols) = tiling.output_tile();
    let (m_tiles, positions_u32) = match &indexed_facts {
        Some((block, experts, _, _)) => {
            if tile_rows != *block {
                return Err(site.refuse(Capability::GroupedTileRows {
                    block: *block,
                    tile_rows,
                }));
            }
            let positions = ExpertGrouping {
                rows: m_rows,
                experts: *experts,
                block: *block,
            }
            .positions();
            let pos_u32 = u32::try_from(positions).map_err(|_| overflow())?;
            (positions.div_ceil(tile_rows), Some(pos_u32))
        }
        None => (m_rows.div_ceil(tile_rows), None),
    };
    let total_n_tiles = if combined_ep.is_some() {
        n_0.div_ceil(tile_cols)
    } else {
        ns.iter()
            .try_fold(0usize, |acc, &n_s| acc.checked_add(n_s.div_ceil(tile_cols)))
            .ok_or_else(overflow)?
    };
    let total_tiles = m_tiles.checked_mul(total_n_tiles).ok_or_else(overflow)?;
    let work_per_tile = if combined_ep.is_some() {
        siblings.saturating_mul(tile_rows).saturating_mul(tile_cols)
    } else {
        tile_rows * tile_cols
    };
    let mut per_dispatch =
        matmul::tiles_per_dispatch(total_tiles, work_per_tile, k, tiling.schedule(), caps);
    if let Some(ceiling) = caps.known_miscompiles.tiled_gemm_max_workgroups {
        per_dispatch = per_dispatch.min((ceiling as usize).saturating_sub(1).max(1));
    }
    let per_dispatch = matmul::wave_aligned_chunk(
        total_tiles,
        per_dispatch,
        caps.compute_units.known().map_or(1, |units| units as usize),
        caps.max_grid[0].max(1) as usize,
    );

    let k_u32 = u32::try_from(k).map_err(|_| overflow())?;
    let m_u32 = u32::try_from(m_rows).map_err(|_| overflow())?;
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
    let meta_words = match &indexed_facts {
        Some((_, _, _, slabs)) => 7 + slabs.len() as u64,
        None => 5,
    };
    let longest = [
        act_numel as u64,
        weight_max_len,
        extra_max_len,
        out_max_len,
        meta_words,
    ]
    .into_iter()
    .max()
    .unwrap_or(0);

    let mut chunks = Vec::new();
    for tile_offset in (0..total_tiles).step_by(per_dispatch.max(1)) {
        let count = (total_tiles - tile_offset).min(per_dispatch);
        let tile_end = tile_offset + count;
        let matmul::FoldedTileGrid { x_groups, grid } =
            matmul::folded_tile_grid(site, count, tiling.workgroup_lanes(), caps)?;
        let offset_u32 = u32::try_from(tile_offset).map_err(|_| overflow())?;
        let end_u32 = u32::try_from(tile_end).map_err(|_| overflow())?;
        let mut meta = vec![k_u32, m_u32, x_groups, offset_u32, end_u32];
        if let (Some(pos_u32), Some((_, experts, _, slabs))) = (positions_u32, &indexed_facts) {
            let experts_u32 = u32::try_from(*experts).map_err(|_| overflow())?;
            meta.push(pos_u32);
            meta.push(experts_u32);
            meta.extend_from_slice(slabs);
        }
        chunks.push(KernelRequest::Contraction(ContractionSpec::SiblingTiled(
            kg::SiblingTiledSpec {
                weights,
                schedule: tiling.schedule(),
                k,
                m_rows,
                ns: ns.clone(),
                epilogues: kg_epilogues.clone(),
                combined: combined_ep.clone(),
                precision,
                activation_stored,
                grid,
                meta,
            },
        )));
    }

    let mut planned = match <[KernelRequest; 1]>::try_from(chunks) {
        Ok([request]) => Planned::generated_bounded(site, request, backend, caps, longest)?,
        Err(requests) => Planned::split(
            requests
                .into_iter()
                .map(|request| {
                    Planned::generated_dispatch_bounded(site, request, backend, caps, longest)
                })
                .collect::<Result<Vec<_>, _>>()?,
        )?,
    };
    finalize(&mut planned, ctx, backend, caps)?;
    Ok(planned)
}
