//! Planning for [`OpKind::SiblingContraction`] (`ContractionSpec::SiblingGemv`, POOT-1756).

use super::gemv_geometry::{
    NO_GEOMETRY, dense_sibling_combined_launch, dense_sibling_separate_launch,
    packed_sibling_combined_geometry, packed_sibling_separate_geometry,
};
use super::{
    Atom, Capability, ContractionSpec, DType, KernelRequest, OpKind, PlanError, Planned, kg, matmul,
};
use crate::packed_block_float::{
    PACKED_LOWERING, PackedKernelOpKind, admit_packed, check_source_addressable,
};
use crate::planner::{PlanCtx, StorageDtypes};
use crate::storage_analysis::dense_contraction_weight_storage;
use crate::types::{StorageKind, ValueStorage};
use poot_graph_ir::{SiblingKind, SiblingOutput};
use poot_target::{Backend, DeviceCaps};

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
        output,
        precision,
    } = &eqn.op
    else {
        unreachable!("sibling::plan is called only for sibling_ops!()");
    };
    if !precision.is_exact() {
        return Err(site.refuse(Capability::DtypeLowering));
    }
    let Some(&n_0) = out_shape.last() else {
        return Err(site.refuse(Capability::DtypeLowering));
    };
    if out_shape.len() < 2 || n_0 == 0 || out_numel != n_0 {
        return Err(
            site.refuse(Capability::KernelGen(kg::KernelGenError::Unsupported {
                request: "sibling_gemv",
                reason: "a sibling contraction lowers only M == 1 decode Gemv shapes",
            })),
        );
    }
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
    if act_aval.shape.len() < 2 || k == 0 || act_numel != k {
        return Err(
            site.refuse(Capability::KernelGen(kg::KernelGenError::Unsupported {
                request: "sibling_gemv",
                reason: "a sibling contraction requires an M == 1 activation vector",
            })),
        );
    }

    let siblings = output.siblings();
    let weight_ops = kind.weight_operands(siblings);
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
                        let leaf_range = output.separate_extra_range(weight_ops, s).unwrap_or(0..0);
                        Some(matmul::epilogue_of_slice(
                            site,
                            ctx,
                            region,
                            matmul::EpilogueSlice {
                                n_heads: 1,
                                out_shape: &sib_out_shape,
                                odt: DType::F32,
                                leaf_range,
                                stores_narrow: false,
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
                kg::SiblingGemvWeights::Packed(format) => {
                    packed_sibling_combined_geometry(
                        site.packed_gemv_pin(),
                        n_0,
                        k,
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
                    leaf_range: (1 + weight_ops)..eqn.inputs.len(),
                    stores_narrow: false,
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

    let spec = kg::SiblingGemvSpec {
        weights,
        mode,
        schedule,
        k,
    };
    let extra_max_len: u64 = eqn
        .inputs
        .iter()
        .skip(1 + weight_ops)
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
    let out_max_len: u64 = ns.iter().map(|&n| n as u64).max().unwrap_or(0);
    let meta_len = spec.metadata().len() as u64;
    let longest = [
        k as u64,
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
