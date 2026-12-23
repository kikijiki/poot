//! Matmul and contraction-epilogue matmul planning, including the choice of the synthesized tiled GEMM.

use super::{
    Atom, Binding, BodyLimits, Capability, ContractionHead, ContractionSpec, DType, Eqn,
    FusedOperand, FusedRegion, Graph, KernelRequest, Layout, MatmulShapes, OpKind, PlanError,
    Planned, PlannedDispatch, RowSpec, Scalar, ScratchId, Sink, Source, ValueId, ViewOperand,
    WeightLayout, fty_ty, kg, out_numel_saturating, value_ids,
};
use crate::Target;
use crate::kernel_mapping::{
    check_widening_step, float_region_leaf_storage, map_fused_op, narrowing_store_op,
};
use crate::npu::NpuLowering;
use crate::planner::{GraphTables, OutputBuffer, PlanCtx, StorageDtypes};
use crate::predicates::Views;
use crate::predicates::{
    is_batched_tileable_matmul_in, is_decode_attn_gemv_in, is_tileable_matmul_in, lds_gemv_width,
    serial_matmul_fold,
};
use crate::refusal::{FusedStepGap, Site};
use crate::types::ScratchDecl;
use poot_graph_ir::{FragmentDtype, LocalId, OperandPrecision};
use poot_target::{AieCaps, AieTargetId, Backend, DeviceCaps};

/// The launch of a `Tiled` contraction of `tiles` workgroups of `tile * tile` threads: the tiles laid out on the X
/// extent, or, above `caps.max_grid[0]`, folded onto a 2-D `(x_groups, y_groups)` grid the body reconstructs as
/// `gy * x_groups + gx` (`x_groups` rides in the kernel's metadata). Beyond `caps.max_grid[1]` too, or on any
/// `usize -> u32` overflow, a typed refusal naming the equation, before any dispatch: a contraction
/// request owns its launch, so no widening ever touches a tiled body (it would corrupt the fixed-size LDS tile).
pub(super) struct FoldedTileGrid {
    /// The X extent in tiles; the metadata word the body reads.
    pub(super) x_groups: u32,
    /// The dispatch grid in threads.
    pub(super) grid: [u32; 3],
}

pub(super) fn folded_tile_grid(
    site: Site<'_>,
    tiles: usize,
    width: usize,
    caps: &DeviceCaps,
) -> Result<FoldedTileGrid, PlanError> {
    let overflow = || site.refuse(Capability::DispatchSizeOverflow);
    let tiles_u32 = u32::try_from(tiles).map_err(|_| overflow())?;
    let limit_x = caps.max_grid[0].max(1);
    let (x_groups, y_groups) = if tiles_u32 <= limit_x {
        (tiles_u32, 1)
    } else {
        let y_groups = tiles_u32.div_ceil(limit_x);
        if y_groups > caps.max_grid[1] {
            return Err(site.refuse(Capability::DispatchGridLimit {
                threads: tiles.saturating_mul(width),
                workgroups_x: tiles,
                workgroup_width: width,
                limit: limit_x as usize,
            }));
        }
        (limit_x, y_groups)
    };
    let threads_x = u32::try_from(width)
        .ok()
        .and_then(|width| x_groups.checked_mul(width))
        .ok_or_else(overflow)?;
    Ok(FoldedTileGrid {
        x_groups,
        grid: [threads_x, y_groups, 1],
    })
}

/// How a plain `MatMul` is lowered. The one decision [`plan`] makes for a `MatMul` and for a `ContractionEpilogue`
/// over one, so the fused head keeps the schedule it had alone. Every route is a generated contraction: the request in the plan's `KernelChoice` is the route, and the launch
/// shaping reads that, not a second derivation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum MatMulRoute {
    /// The register-tiled GEMM (`kg::DenseTiledWeight::KnF32`) over an f32 `[K, N]` weight shared by every row.
    Tileable,
    /// The register-tiled GEMM with a `[K, N]` weight slab per batch entry (block): the per-expert MoE GEMM and
    /// the prefill attention matmuls.
    BatchedTileable,
    /// The decode attention `scores @ V` GEMV.
    AttnGemv,
    /// The one-thread-per-output kernel every other `MatMul` lands on.
    Serial,
}

/// Choose `eqn`'s `MatMul` route.
pub(super) fn matmul_route(
    g: GraphTables<'_>,
    eqn: &Eqn,
    out_shape: &[usize],
    out_numel: usize,
    caps: &DeviceCaps,
) -> MatMulRoute {
    if is_tileable_matmul_in(g, eqn) {
        MatMulRoute::Tileable
    } else if is_batched_tileable_matmul_in(g, eqn) {
        MatMulRoute::BatchedTileable
    } else if is_decode_attn_gemv_in(g, eqn, out_shape, out_numel, caps) {
        MatMulRoute::AttnGemv
    } else {
        MatMulRoute::Serial
    }
}

/// Whether `eqn`, a contraction head, takes an epilogue without losing its schedule: the head is planned as it
/// stands (no epilogue), and its request's generator says whether it carries one
/// ([`KernelChoice::accepts_epilogue`](super::KernelChoice)). The epilogue fuse rule forms a
/// [`OpKind::ContractionEpilogue`] only over such a head, and the fused equation plans the same schedule with the
/// epilogue in its store, so no head trades a faster schedule for a fused store. A head the planner refuses is
/// never fused: it would be refused with its epilogue too.
pub(crate) fn epilogue_head_lowers(
    g: &Graph,
    eqn: &Eqn,
    target: &Target,
    views: &Views,
    limits: &BodyLimits,
) -> bool {
    super::plan_eqn_compiled(g, eqn, target, views, limits, None, OutputBuffer::Fresh)
        .is_ok_and(|planned| planned.choice.accepts_epilogue())
}

/// The kernelgen [`kg::Epilogue`] of a `ContractionEpilogue`'s `region` over output shape `out_shape` and
/// dtype `odt`: local 0 is the head result, locals `1..n_inputs` the eqn's extra inputs (leaves), later locals
/// the steps. A leaf has the head's dtype (a float the generated bodies round through), or, under an f32
/// epilogue, is a BF16 weight (a bias) that a `Cast` step widens by reading it through its packed lane
/// (`const_lanes.packed(position)`, the storage plan's choice); anything else is a typed refusal. A region whose last
/// step narrows its f32 result (POOT-1448) is an f32 epilogue with a narrow store, which `stores_narrow` says the
/// body that runs it has; without it the step is refused.
/// Epilogue slice parameters for [`epilogue_of_slice`]: `n_heads` leading region locals (`0` -> `Head`,
/// `1..n_heads` -> `Sibling(s)`), explicit output shape/dtype, and the operand range in `eqn.inputs` supplying the
/// region's extra leaves (`n_heads..n_inputs`).
pub(super) struct EpilogueSlice<'a> {
    pub(super) n_heads: usize,
    pub(super) out_shape: &'a [usize],
    pub(super) odt: DType,
    pub(super) leaf_range: std::ops::Range<usize>,
    pub(super) stores_narrow: poot_target::TwoByteFloats,
}

pub(super) fn epilogue_of(
    site: Site<'_>,
    ctx: &PlanCtx<'_>,
    head_operands: usize,
    region: &FusedRegion,
    stores_narrow: poot_target::TwoByteFloats,
) -> Result<kg::Epilogue, PlanError> {
    epilogue_of_slice(
        site,
        ctx,
        region,
        EpilogueSlice {
            n_heads: 1,
            out_shape: ctx.out_shape,
            odt: ctx.odt,
            leaf_range: head_operands..ctx.eqn.inputs.len(),
            stores_narrow,
        },
    )
}

pub(super) fn epilogue_of_slice(
    site: Site<'_>,
    ctx: &PlanCtx<'_>,
    region: &FusedRegion,
    slice: EpilogueSlice<'_>,
) -> Result<kg::Epilogue, PlanError> {
    let PlanCtx {
        g,
        eqn,
        const_lanes,
        ..
    } = *ctx;
    let EpilogueSlice {
        n_heads,
        out_shape,
        odt,
        leaf_range,
        stores_narrow,
    } = slice;
    // A region whose last step narrows its f32 result (POOT-1448) computes in f32 and stores the narrow dtype.
    let narrowed = region.narrowed_output();
    let odt = if narrowed.is_some() { DType::F32 } else { odt };
    let dt = match odt {
        DType::F32 | DType::BF16 | DType::F16 => fty_ty(odt),
        _ => None,
    }
    .ok_or_else(|| site.refuse(Capability::DtypeLowering))?;
    let last_step = region.steps.len().checked_sub(1);
    let mut leaves = Vec::with_capacity(leaf_range.len());
    for position in leaf_range {
        let Some(Atom::Value(value)) = eqn.inputs.get(position) else {
            return Err(site.refuse(Capability::DtypeLowering));
        };
        let leaf_dtype = g.aval(*value).dtype;
        let storage = if leaf_dtype == odt {
            None
        } else if odt == DType::F32 && leaf_dtype == DType::BF16 {
            let packed = const_lanes.packed(position);
            Some(float_region_leaf_storage(site, leaf_dtype, packed)?)
        } else {
            return Err(site.refuse(Capability::DtypeLowering));
        };
        leaves.push(kg::EpilogueLeaf {
            shape: g.aval(*value).shape.clone(),
            storage,
        });
    }
    let n_inputs = region.n_inputs;
    let local = |id: LocalId| match id.index() {
        0 => kg::EpilogueInput::Head,
        s if s < n_heads => kg::EpilogueInput::Sibling(s),
        id if id < n_inputs => kg::EpilogueInput::Leaf(id - n_heads),
        id => kg::EpilogueInput::Step(id - n_inputs),
    };
    let steps = region
        .steps
        .iter()
        .enumerate()
        .map(|(j, step)| {
            let op = match narrowed {
                Some(to) if Some(j) == last_step => narrowing_store_op(site, to, stores_narrow)?,
                _ => {
                    check_widening_step(site, step.op, &step.inputs, |id| {
                        (n_heads..n_inputs).contains(&id.index())
                    })?;
                    map_fused_op(site, step.op)?
                }
            };
            Ok(kg::EpilogueStep {
                op: kg::FloatOp::new(op)
                    .map_err(|error| site.refuse(Capability::KernelGen(error)))?,
                inputs: step
                    .inputs
                    .iter()
                    .map(|operand| match operand {
                        FusedOperand::Local(id) => Ok(local(*id)),
                        FusedOperand::Lit(Scalar::F32(value)) => Ok(kg::EpilogueInput::Lit(*value)),
                        FusedOperand::Lit(Scalar::I32(value)) => {
                            Ok(kg::EpilogueInput::Lit(*value as f32))
                        }
                        FusedOperand::PackLane { .. } => Err(site
                            .refuse(Capability::FusedStep(FusedStepGap::PackedLaneInFloatRegion))),
                    })
                    .collect::<Result<Vec<_>, PlanError>>()?,
            })
        })
        .collect::<Result<Vec<_>, PlanError>>()?;
    Ok(kg::Epilogue {
        dt,
        out_shape: out_shape.to_vec(),
        leaves,
        steps,
        output: local(region.output),
    })
}

/// Whether this family lowers these storage dtypes: the matmul bodies take BF16 and F16 operands and
/// outputs, and never a packed E4M3FN payload.
pub(super) fn admits_dtypes(dtypes: StorageDtypes) -> Result<(), Capability> {
    if dtypes.touches_e4m3fn() {
        Err(Capability::E4m3Storage)
    } else {
        Ok(())
    }
}

/// The tiled shape of `blocks` products of `m_per_block` rows against an f32 `[K, N]` weight (the plain matmul's tiled
/// route).
fn kn_f32_shape(
    precision: OperandPrecision,
    blocks: usize,
    m_per_block: usize,
    n: usize,
    k: usize,
) -> kg::TiledShape {
    kg::TiledShape {
        blocks,
        m_per_block,
        out_per_block: n,
        k,
        layout: WeightLayout::Kn,
        rows: poot_kernelgen::TiledRows::Dense,
        narrowed: precision.fragment_dtype(),
        weight: kg::StagedWeight::Dense {
            bits: kg::DenseTiledWeight::KnF32.bits(),
        },
        activation_stored: None,
    }
}

/// The tiled shape the cost model ranks for a `MatMul` that takes a tiled route, read as it declares (POOT-1476); `None`
/// for any other op or route, none of which has a matrix-unit schedule.
pub(super) fn matmul_cost_shape(g: &Graph, eqn: &Eqn, caps: &DeviceCaps) -> Option<kg::TiledShape> {
    let OpKind::MatMul { precision, .. } = eqn.op else {
        return None;
    };
    let tables = GraphTables::from(g);
    let out_shape = &g.aval(eqn.out).shape;
    let out_numel = out_numel_saturating(out_shape);
    let ids = value_ids(eqn);
    let a = &g.aval(ids[0]).shape;
    let r = out_shape.len();
    let (nn, kk) = (out_shape[r - 1], a[a.len() - 1]);
    match matmul_route(tables, eqn, out_shape, out_numel, caps) {
        MatMulRoute::Tileable => Some(kn_f32_shape(precision, 1, out_numel / nn.max(1), nn, kk)),
        MatMulRoute::BatchedTileable => Some(kn_f32_shape(
            precision,
            out_shape[..r - 2].iter().product(),
            out_shape[r - 2],
            nn,
            kk,
        )),
        MatMulRoute::AttnGemv | MatMulRoute::Serial => None,
    }
}

/// What an AIE core multiplies a matmul with, read as `precision` says, over operands stored `a` and `b` with
/// result `out`: the scalar F32 core for exact F32 operands to F32, the bf16 matrix unit for a contraction
/// narrowed to bf16, each operand as bound (an F32 one is rounded in the core) and storing F32 or narrowing
/// once to BF16. `None` when no AIE schedule reads the operands or writes the output that way.
fn aie_multiply(
    precision: OperandPrecision,
    [a, b, out]: [DType; 3],
    transposed: bool,
) -> Option<kg::AieMultiply> {
    let bound = |dtype| match dtype {
        DType::F32 => Some(kg::FragmentOperand::F32),
        DType::BF16 => Some(kg::FragmentOperand::Bf16),
        _ => None,
    };
    match (precision, transposed) {
        (OperandPrecision::Exact, false) => {
            (a == DType::F32 && b == DType::F32 && out == DType::F32)
                .then_some(kg::AieMultiply::ScalarF32)
        }
        (OperandPrecision::Exact, true) => {
            if a == DType::F32 && out == DType::F32 {
                Some(kg::AieMultiply::ScalarTransposed { b: bound(b)? })
            } else {
                None
            }
        }
        (OperandPrecision::Narrow(FragmentDtype::Bf16), false) => {
            Some(kg::AieMultiply::Bf16Fragments {
                a: bound(a)?,
                b: bound(b)?,
                out: bound(out)?,
            })
        }
        (OperandPrecision::Narrow(FragmentDtype::Bf16), true) => {
            Some(kg::AieMultiply::Bf16FragmentsTransposed {
                a: bound(a)?,
                b: bound(b)?,
                out: bound(out)?,
            })
        }
        (
            OperandPrecision::Narrow(FragmentDtype::F16) | OperandPrecision::QuantizedActivation(_),
            _,
        ) => None,
    }
}

/// The dtypes of `A`, `B` and the result of the matmul or dense contraction `eqn`, paired with whether `B` is
/// stored transposed (`[N, K]`); `None` for any other equation.
fn aie_matmul_dtypes(g: GraphTables<'_>, eqn: &Eqn) -> Option<([DType; 3], bool)> {
    let transposed = match eqn.op {
        OpKind::MatMul { .. } => false,
        OpKind::DenseContraction { .. } => true,
        _ => return None,
    };
    let ids = value_ids(eqn);
    let (&a, &b) = (ids.first()?, ids.get(1)?);
    Some((
        [g.aval(a).dtype, g.aval(b).dtype, g.aval(eqn.out).dtype],
        transposed,
    ))
}

/// Whether the AIE core's matrix unit runs `eqn`, a matmul read narrowed (POOT-1665, POOT-1696): what
/// `select_operand_precision` asks on an AIE target. `plan` is the planner's one plan of the equation. The
/// rule is plain: under `narrow` an F32 matmul is rounded to bf16 wherever the unit admits it, with no cost to
/// weigh (a long chain of very small matmuls is slower than exact, which is what `exact` is for), and `exact`
/// never asks.
///
/// An equation that is not a matmul is not the unit's, and is not planned here: it stays exact, and its exact plan
/// says what the target lacks for it. Of the unit's own refusals, only the two that say this cut does not fit the part
/// ([`Capability::AieSchedule`] and [`Capability::AieLimit`]) leave the matmul exact, and only where the scalar
/// schedule reads its operands. A fit refusal with no scalar schedule to fall back on (a BF16 operand) is the
/// matmul's refusal, and so is every other one, a link recipe built wrong among them. A matmul the unit has no
/// schedule for at all (for example, F16 operands) is asked too and is refused with the unit's cause.
///
/// # Errors
///
/// The unit's refusal, with its own cause, where the matmul cannot stay exact.
pub(super) fn aie_matrix_unit_runs(
    g: &Graph,
    eqn: &Eqn,
    plan: impl FnOnce() -> Result<Planned, PlanError>,
) -> Result<bool, PlanError> {
    let Some((dtypes, transposed)) = aie_matmul_dtypes(GraphTables::from(g), eqn) else {
        return Ok(false);
    };
    match plan() {
        Ok(_) => Ok(true),
        Err(PlanError::Refused(refusal))
            if matches!(
                refusal.missing,
                Capability::AieSchedule | Capability::AieLimit(_)
            ) && aie_multiply(OperandPrecision::Exact, dtypes, transposed).is_some() =>
        {
            Ok(false)
        }
        Err(error) => Err(error),
    }
}

/// Extract `[batch, m, k, n]` for an AIE contraction over dense operands `a_shape` and `b_shape` producing
/// `out_shape`:
/// - When `B` has no non-unit leading dimensions (e.g. rank-2 `[K, N]` or `[N, K]`, or `[1, ..., K, N]`),
///   leading dimensions of `A` collapse into `m` with `batch = 1`.
/// - When `B` is untransposed and `A`, `B`, and `out` share identical non-trivial leading batch dimensions,
///   their product becomes `batch` (`[batch, m, k] x [batch, k, n] -> [batch, m, n]`).
/// - Non-trivial batch broadcasts (where `A` or `B` broadcasts across a batch axis > 1) return `None`.
fn aie_contraction_extents(
    a_shape: &[usize],
    b_shape: &[usize],
    out_shape: &[usize],
    transposed: bool,
) -> Option<[usize; 4]> {
    let (&[am, k], a_lead) = (a_shape.last_chunk::<2>()?, &a_shape[..a_shape.len() - 2]);
    let (&[b0, b1], b_lead) = (b_shape.last_chunk::<2>()?, &b_shape[..b_shape.len() - 2]);
    let (&[om, on], out_lead) = (
        out_shape.last_chunk::<2>()?,
        &out_shape[..out_shape.len() - 2],
    );
    let (bk, n) = if transposed { (b1, b0) } else { (b0, b1) };
    if bk != k || om != am || on != n {
        return None;
    }
    if a_lead.contains(&0) || b_lead.contains(&0) || out_lead.contains(&0) {
        return None;
    }
    fn strip_ones(dims: &[usize]) -> &[usize] {
        let first = dims.iter().position(|&d| d != 1).unwrap_or(dims.len());
        &dims[first..]
    }
    let (a_sig, b_sig, out_sig) = (strip_ones(a_lead), strip_ones(b_lead), strip_ones(out_lead));
    if b_sig.is_empty() && a_sig == out_sig {
        let total_m = a_lead.iter().try_fold(am, |acc, &d| acc.checked_mul(d))?;
        Some([1, total_m, k, n])
    } else if !transposed && a_sig == b_sig && a_sig == out_sig {
        let batch = a_lead
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))?;
        Some([batch, am, k, n])
    } else {
        None
    }
}

/// An AIE target's plan of a matmul or dense contraction (POOT-1283, POOT-1665, POOT-1666, POOT-1725): a dense
/// `[..., M, K] x [..., K, N]` (or transposed `[..., M, K] x [N, K]`) product to F32 or BF16, over exact F32/BF16
/// operands or operands narrowed to bf16, cut as the NPU's lowering says fits the part. Non-trivial batch
/// broadcasts, f16 or epilogue-carrying contractions, or exact BF16 contractions are refused.
pub(super) fn plan_aie(
    ctx: &PlanCtx<'_>,
    target: AieTargetId,
    caps: &AieCaps,
    npu: &dyn NpuLowering,
) -> Result<Planned, PlanError> {
    let PlanCtx { g, eqn, .. } = *ctx;
    let site = ctx.site(target);
    let (precision, transposed) = match &eqn.op {
        OpKind::MatMul { precision, .. } => (*precision, false),
        OpKind::DenseContraction { precision, .. } => (*precision, true),
        _ => return Err(site.refuse(Capability::GpuOnly)),
    };
    let multiply = aie_matmul_dtypes(g, eqn)
        .and_then(|(dtypes, _)| aie_multiply(precision, dtypes, transposed))
        .ok_or_else(|| site.refuse(Capability::DtypeLowering))?;
    let ids = value_ids(eqn);
    let shape = |position: usize| ids.get(position).map(|&id| g.aval(id).shape.as_slice());
    let (Some(a_shape), Some(b_shape)) = (shape(0), shape(1)) else {
        return Err(site.refuse(Capability::AieSchedule));
    };
    let Some(extents) = aie_contraction_extents(a_shape, b_shape, ctx.out_shape, transposed) else {
        return Err(site.refuse(Capability::AieSchedule));
    };
    let tiling = npu
        .tile_contraction(extents, multiply, target, caps)
        .map_err(|missing| site.refuse(missing))?;
    Planned::aie_contraction(site, tiling, multiply, target)
}

/// Plan one matmul-family equation (`MatMul`, or a `ContractionEpilogue` over a `MatMul` head).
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
        odt,
        ..
    } = *ctx;
    let site = ctx.site(backend);
    let shape = |vid: ValueId| g.aval(vid).shape.clone();
    let ids = value_ids(eqn);
    let fty = |dtype| fty_ty(dtype).ok_or_else(|| site.refuse(Capability::DtypeLowering));
    // How the equation reads its operands: every schedule below implements it.
    let precision = eqn.op.operand_precision().unwrap_or_default();
    let generate = |request: KernelRequest| Planned::generated(site, request, backend, caps);
    let planned = match &eqn.op {
        OpKind::MatMul { .. } => {
            let (a, b) = (shape(ids[0]), shape(ids[1]));
            let r = out_shape.len();
            let (nn, kk) = (out_shape[r - 1], a[a.len() - 1]);
            let route = matmul_route(g, eqn, out_shape, out_numel, caps);
            let shapes = || MatmulShapes {
                out_shape: out_shape.to_vec(),
                a_shape: a.clone(),
                b_shape: b.clone(),
            };
            // card 181 Bug 2: the one-thread-per-output reference kernel folds past the wg-bump's own
            // ceiling onto the same 2-D grid Unary/Binary/scatter/DUS use (see `is_elementwise_2d`).
            let serial = || {
                refuse_unless_exact(site, precision)?;
                generate(KernelRequest::Contraction(ContractionSpec::Serial {
                    dt: fty(odt)?,
                    epilogue: None,
                    shapes: shapes(),
                    fold: serial_matmul_fold(out_numel, caps),
                }))
            };
            // Every route plans a kernel whose single element type covers operands and output, so a mixed
            // operand/output matmul has no lowering: no pass widens an operand (POOT-1628), so every such matmul that
            // reaches here (a BF16 `[K, N]` decode projection, a prefill matmul over a BF16 weight) is refused by
            // name on every backend rather than read as f32 words.
            if ids[..2].iter().any(|&id| g.aval(id).dtype != odt) {
                return Err(site.refuse(Capability::DtypeLowering));
            }
            match route {
                MatMulRoute::Tileable => {
                    // The register-tiled GEMM over the f32 `[K, N]` weight, staged along `N` (POOT-1403).
                    // `is_tileable_matmul_in` gates the shapes (M > 1, rank-2 `[K, N]` weight) and the F32
                    // operands this f32 body reads.
                    dense_tiled_plan(
                        site,
                        backend,
                        caps,
                        kn_f32_shape(precision, 1, out_numel / nn.max(1), nn, kk),
                        DenseTiledBody::f32_kn(None, precision),
                    )?
                }
                MatMulRoute::BatchedTileable => {
                    // A[..,M,K] @ B[..,K,N] -> [..,M,N], one block of the register-tiled GEMM per batch entry
                    // over its own weight slab: E for the MoE per-expert GEMM (rank-3), or B*H for the prefill
                    // attention matmuls (rank-4). The same body as the shared-weight GEMM, block-major in its
                    // tile order, so the same dispatch splitting covers it.
                    dense_tiled_plan(
                        site,
                        backend,
                        caps,
                        kn_f32_shape(
                            precision,
                            out_shape[..r - 2].iter().product(),
                            out_shape[r - 2],
                            nn,
                            kk,
                        ),
                        DenseTiledBody::f32_kn(None, precision),
                    )?
                }
                MatMulRoute::AttnGemv => {
                    // decode attention scores@V: LDS-parallel reduction over cap (card 143 Lever 1b).
                    refuse_unless_exact(site, precision)?;
                    generate(KernelRequest::Contraction(
                        ContractionSpec::AttnScoresVGemv {
                            cap: kk,
                            d: nn,
                            width: lds_gemv_width(caps),
                            numel: out_numel,
                        },
                    ))?
                }
                MatMulRoute::Serial => {
                    // The naive one-thread-per-output fallback. A batched `Q @ K^T` at long ISL crosses
                    // `is_batched_tileable_matmul_in`'s device-known-miscompile tile-count ceiling well before its
                    // output numel crosses the 2-D fold's ceiling, so it lands here.
                    serial()?
                }
            }
        }
        OpKind::ContractionEpilogue {
            head: head @ ContractionHead::MatMul { .. },
            prologue,
            region,
        } => {
            if prologue.is_some() {
                return Err(site.refuse(Capability::DtypeLowering));
            }
            // The head's operands and result share one dtype (the fuse rule's contract), and the generated
            // serial kernel is the lowering: it rounds the f32 accumulator through that dtype before the
            // epilogue reads it, as the unfused program's store does.
            if ids[..head.operands()]
                .iter()
                .any(|&id| g.aval(id).dtype != odt)
            {
                return Err(site.refuse(Capability::DtypeLowering));
            }
            let epilogue = epilogue_of(
                site,
                ctx,
                head.operands(),
                region,
                // Only the dense tiled body stores a narrowed output (POOT-1448).
                poot_target::TwoByteFloats::NONE,
            )?;
            // The route the unfused head takes: the generated tiled GEMM stores the epilogue's result per output
            // element, over the shared `[K, N]` weight or, per batch entry, over its own slab.
            let (a, nn) = (shape(ids[0]), out_shape[out_shape.len() - 1]);
            let r = out_shape.len();
            let tiled = match matmul_route(g, eqn, out_shape, out_numel, caps) {
                MatMulRoute::Tileable => Some(kn_f32_shape(
                    precision,
                    1,
                    out_numel / nn.max(1),
                    nn,
                    a[a.len() - 1],
                )),
                MatMulRoute::BatchedTileable => Some(kn_f32_shape(
                    precision,
                    out_shape[..r - 2].iter().product(),
                    out_shape[r - 2],
                    nn,
                    a[a.len() - 1],
                )),
                MatMulRoute::AttnGemv | MatMulRoute::Serial => None,
            };
            if let Some(tiled) = tiled {
                return dense_tiled_plan(
                    site,
                    backend,
                    caps,
                    tiled,
                    DenseTiledBody::f32_kn(Some(epilogue), precision),
                );
            }
            refuse_unless_exact(site, precision)?;
            generate(KernelRequest::Contraction(ContractionSpec::Serial {
                dt: fty(odt)?,
                epilogue: Some(epilogue),
                shapes: MatmulShapes {
                    out_shape: out_shape.to_vec(),
                    a_shape: shape(ids[0]),
                    b_shape: shape(ids[1]),
                },
                fold: serial_matmul_fold(out_numel, caps),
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
        | elementwise_ops!()
        | attention_ops!()
        | scan_ops!()
        | block_top_k_ops!()
        | stable_rank_ops!()
        | cast_ops!()
        | movement_ops!()
        | sampling_ops!() => unreachable!("plan_eqn routes only matmul ops here"),
    };
    Ok(planned)
}

/// One dispatch of a register-tiled contraction: its thread grid and metadata buffer (`[K, out_per_block,
/// m_per_block, x_groups, tile_offset]`).
pub(super) struct TiledDispatch {
    pub(super) grid: [u32; 3],
    pub(super) meta: Vec<u32>,
}

/// Minimum total contraction depth `K` before Split-K is considered, so Stage-1 work amortizes the
/// Stage-2 reduction launch and partial-buffer memory traffic.
const SPLIT_K_MIN_K: usize = 256;

/// Minimum `K` elements each Split-K slice computes, keeping every slice's K-loop amortized against
/// partial-tile store/load overhead.
const SPLIT_K_MIN_K_PER_SLICE: usize = 64;

/// Minimum total multiply-accumulates (`blocks * M * N * K`) before Split-K is considered, so tiny
/// launch-latency-bound contractions stay a single dispatch instead of paying a second launch for Stage 2.
const SPLIT_K_MIN_MACS: u64 = 131_072;

/// Choose the Split-K slice count for a non-grouped tiled contraction (`1` when unsplit, `>= 2` when splitting
/// across `K` fills an under-utilized device).
///
/// Splits only when:
/// - the tiling is not pinned (calibration sweeps benchmark one raw tiling),
/// - rows are dense (not grouped MoE),
/// - `caps.compute_units` is known (`>= 2`) and spatial tiles `blocks * tiles_m * tiles_n` leave more than a
///   quarter of compute units idle (`base_tiles * 4 < cu * 3`),
/// - `K` is large enough (`K >= SPLIT_K_MIN_K`) to give every slice at least one round and
///   `SPLIT_K_MIN_K_PER_SLICE` elements, and
/// - the `[split_k, out_numel]` FP32 scratch buffer and both stage grids fit the device's limits without
///   crossing `tiled_gemm_max_workgroups` or a watchdog dispatch split.
pub(crate) fn choose_split_k(
    shape: kg::TiledShape,
    tiling: kg::RegisterTiling,
    base_tiles: usize,
    caps: &DeviceCaps,
    pinned: bool,
) -> usize {
    if pinned || !matches!(shape.rows, kg::TiledRows::Dense) {
        return 1;
    }
    let Some(cu) = caps.compute_units.known() else {
        return 1;
    };
    let cu = cu as usize;
    if cu < 2 || shape.k < SPLIT_K_MIN_K || base_tiles == 0 || base_tiles * 4 >= cu * 3 {
        return 1;
    }
    let Some(out_numel) = shape
        .blocks
        .checked_mul(shape.m_per_block)
        .and_then(|v| v.checked_mul(shape.out_per_block))
    else {
        return 1;
    };
    if out_numel == 0 || (out_numel as u64).saturating_mul(shape.k as u64) < SPLIT_K_MIN_MACS {
        return 1;
    }
    let (tile_rows, tile_cols) = tiling.output_tile();
    if tiles_per_dispatch(
        base_tiles,
        tile_rows * tile_cols,
        shape.k,
        tiling.schedule(),
        caps,
    ) < base_tiles
    {
        return 1;
    }
    let reduce_width = split_k_reduce_width(out_numel, caps);
    let reduce_groups = out_numel.div_ceil(reduce_width).max(1);
    if reduce_groups.div_ceil(caps.max_grid[0].max(1) as usize) > caps.max_grid[1].max(1) as usize {
        return 1;
    }
    let wanted = cu.div_ceil(base_tiles).max(2);
    let kt_total = shape.k.div_ceil(tiling.depth().max(1));
    let max_by_k = kt_total.min(shape.k / SPLIT_K_MIN_K_PER_SLICE);
    let max_by_wg = caps
        .known_miscompiles
        .tiled_gemm_max_workgroups
        .map_or(usize::MAX, |ceiling| {
            (ceiling as usize).saturating_sub(1).max(1) / base_tiles
        });
    let Some(slice_bytes) = (out_numel as u64).checked_mul(std::mem::size_of::<f32>() as u64)
    else {
        return 1;
    };
    let max_by_buffer = usize::try_from(caps.max_buffer_bytes / slice_bytes).unwrap_or(usize::MAX);
    let max_grid_tiles = (caps.max_grid[0].max(1) as u64)
        .saturating_mul(caps.max_grid[1].max(1) as u64)
        .min(u32::MAX as u64);
    let max_by_grid = usize::try_from(max_grid_tiles / base_tiles as u64).unwrap_or(usize::MAX);
    let split_k = wanted
        .min(max_by_k)
        .min(max_by_wg)
        .min(max_by_buffer)
        .min(max_by_grid);
    if split_k >= 2 { split_k } else { 1 }
}

/// Workgroup width for the multi-row Stage-2 Split-K reduction kernel.
fn split_k_reduce_width(out_numel: usize, caps: &DeviceCaps) -> usize {
    kg::Workgroup::for_threads(out_numel, caps)
        .lanes()
        .min(caps.max_workgroup_size[0] as usize)
        .min(caps.max_workgroup_invocations as usize)
        .max(1)
}

/// Row-major strides for `shape`.
fn row_major_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1usize; shape.len()];
    for axis in (0..shape.len().saturating_sub(1)).rev() {
        strides[axis] = strides[axis + 1].saturating_mul(shape[axis + 1]);
    }
    strides
}

/// Stage-2 Split-K reduction dispatch: sums the `[split_k, out_numel]` FP32 partials in `Scratch(0)` along
/// `split_k` using the multi-row `RowSpec::Fused` machinery (zero LDS, zero barriers, coalesced loads), then
/// applies any contraction `epilogue` once per output element before writing `Sink::Out`.
pub(super) fn split_k_reduce_dispatch(
    site: Site<'_>,
    out_numel: usize,
    split_k: usize,
    epilogue: Option<&kg::Epilogue>,
    head_operands: usize,
    backend: Backend,
    caps: &DeviceCaps,
) -> Result<PlannedDispatch, PlanError> {
    let single_dim = [out_numel];
    let out_shape: &[usize] = match epilogue {
        Some(ep) if !ep.leaves.is_empty() => ep.out_shape.as_slice(),
        _ => &single_dim,
    };
    let mut row_shape = out_shape.to_vec();
    row_shape.push(split_k);
    let mut partial_strides = row_major_strides(out_shape);
    partial_strides.push(out_numel);

    let extra_leaves = epilogue.map_or(0, |ep| ep.leaves.len());
    let mut leaves = Vec::with_capacity(1 + extra_leaves);
    let mut leaf_storage = Vec::with_capacity(1 + extra_leaves);
    leaves.push(ViewOperand {
        shape: row_shape.clone(),
        layout: Layout {
            strides: partial_strides,
            offset: 0,
        },
    });
    leaf_storage.push(poot_target::BufferStorage::f32());

    let mut steps = vec![kg::RowOp::Reduce {
        op: kg::RowReduce::Sum,
        input: kg::FusedInput::Leaf(kg::LeafId::new(0)),
    }];
    let output = if let Some(ep) = epilogue {
        for (j, leaf) in ep.leaves.iter().enumerate() {
            let mut leaf_shape = leaf.shape.clone();
            leaf_shape.push(1);
            let layout = Layout::contiguous(&leaf_shape);
            leaves.push(ViewOperand {
                shape: leaf_shape,
                layout,
            });
            leaf_storage.push(leaf.storage.unwrap_or_else(poot_target::BufferStorage::f32));
            steps.push(kg::RowOp::ScalarLeaf {
                leaf: kg::LeafId::new(1 + j),
            });
        }
        let map_input = |input: kg::EpilogueInput| -> Result<kg::FusedInput, PlanError> {
            match input {
                kg::EpilogueInput::Head => Ok(kg::FusedInput::Step(kg::StepId::new(0))),
                kg::EpilogueInput::Leaf(j) => Ok(kg::FusedInput::Step(kg::StepId::new(1 + j))),
                kg::EpilogueInput::Step(s) => {
                    Ok(kg::FusedInput::Step(kg::StepId::new(1 + extra_leaves + s)))
                }
                kg::EpilogueInput::Lit(v) => Ok(kg::FusedInput::Lit(v)),
                kg::EpilogueInput::Sibling(_) => Err(site.refuse(Capability::DtypeLowering)),
            }
        };
        for step in &ep.steps {
            let inputs = step
                .inputs
                .iter()
                .copied()
                .map(map_input)
                .collect::<Result<Vec<_>, _>>()?;
            steps.push(kg::RowOp::Pointwise {
                op: step.op.get(),
                inputs,
            });
        }
        match ep.output {
            kg::EpilogueInput::Head => kg::RowValue::Step(kg::StepId::new(0)),
            kg::EpilogueInput::Leaf(j) => kg::RowValue::Step(kg::StepId::new(1 + j)),
            kg::EpilogueInput::Step(s) => kg::RowValue::Step(kg::StepId::new(1 + extra_leaves + s)),
            kg::EpilogueInput::Lit(v) => {
                steps.push(kg::RowOp::Pointwise {
                    op: kg::FusedScalarOp::Widen,
                    inputs: vec![kg::FusedInput::Lit(v)],
                });
                kg::RowValue::Step(kg::StepId::new(steps.len() - 1))
            }
            kg::EpilogueInput::Sibling(_) => return Err(site.refuse(Capability::DtypeLowering)),
        }
    } else {
        kg::RowValue::Step(kg::StepId::new(0))
    };

    let width = split_k_reduce_width(out_numel, caps);
    let request = KernelRequest::Row(RowSpec::Fused {
        row_shape,
        numel: out_numel.saturating_mul(split_k),
        leaves,
        kernel: kg::RowKernel {
            n_leaves: leaf_storage.len(),
            leaf_storage,
            n_cols: split_k,
            steps,
            output,
            side_outputs: Vec::new(),
        },
        width,
        schedule: kg::RowSchedule {
            multi_row: true,
            ..kg::RowSchedule::SCALAR
        },
    });
    let mut reads = Vec::with_capacity(1 + extra_leaves);
    reads.push(Source::Scratch(ScratchId::new(0)));
    reads.extend((0..extra_leaves).map(|j| Source::Operand(head_operands + j)));
    Ok(Planned::generated_dispatch(site, request, backend, caps)?
        .bound(Binding::new(reads, Sink::Out)))
}

/// The register tiling of `shape` on `caps` ([`kg::RegisterTiling::choose`]) and its unsplit launch (`split_k = 1`).
pub(super) fn register_tiled_launch(
    site: Site<'_>,
    shape: kg::TiledShape,
    caps: &DeviceCaps,
) -> Result<(kg::RegisterTiling, Vec<TiledDispatch>), PlanError> {
    let (tiling, _, dispatches) = register_tiled_launch_inner(site, shape, caps, false)?;
    Ok((tiling, dispatches))
}

/// The register tiling of `shape` on `caps`, its Split-K slice count (`1` when unsplit, `>= 2` when Split-K),
/// and its Stage-1 dispatches.
pub(super) fn register_tiled_launch_split_k(
    site: Site<'_>,
    shape: kg::TiledShape,
    caps: &DeviceCaps,
) -> Result<(kg::RegisterTiling, usize, Vec<TiledDispatch>), PlanError> {
    register_tiled_launch_inner(site, shape, caps, true)
}

fn register_tiled_launch_inner(
    site: Site<'_>,
    shape: kg::TiledShape,
    caps: &DeviceCaps,
    allow_split_k: bool,
) -> Result<(kg::RegisterTiling, usize, Vec<TiledDispatch>), PlanError> {
    let overflow = || site.refuse(Capability::DispatchSizeOverflow);
    // A tiling the compile pinned is the tiling or a refusal naming it, for an exact and a narrowed read alike
    // (POOT-1494); the device's candidates are the only tilings it can run.
    let tiling = if let Some(pin) = site.tiling_pin() {
        if !pin.runs_over(shape, caps) {
            return Err(site.refuse(Capability::PinnedTilingNotRunnable {
                pinned: pin.schedule(),
            }));
        }
        pin
    } else if shape.narrowed.is_some() {
        // A narrowed read runs on a matrix unit or not at all (POOT-1476): the op is narrowed because its
        // fragment tiling won the selection (`RegisterTiling::select`, POOT-1505), and a scalar tiling would round for
        // no speed. A refusal, never a silent exact plan.
        kg::RegisterTiling::tiling_of(shape, caps, site.feasibility())
            .ok_or_else(|| site.refuse(Capability::NoMatrixUnitSchedule))?
    } else {
        match site.feasibility() {
            kg::Feasibility::Model => kg::RegisterTiling::choose(shape, caps),
            // With feedback a tiling runs only where the compiler holds it: no fallback that may spill.
            compiled @ kg::Feasibility::Compiled(_) => {
                kg::RegisterTiling::tiling_of(shape, caps, compiled)
                    .ok_or_else(|| site.refuse(Capability::NoTilingHoldsItsRegisters))?
            }
        }
    };
    let (tile_rows, tile_cols) = tiling.output_tile();
    // A grouping's tile is one output tile: a tiling of other rows would read two buckets' rows as one expert's.
    if !shape.admits_tile_rows(tile_rows) {
        return Err(site.refuse(Capability::GroupedTileRows {
            block: match shape.rows {
                kg::TiledRows::Grouped { block, .. } => block,
                kg::TiledRows::Dense => tile_rows,
            },
            tile_rows,
        }));
    }
    let grid_rows = shape.grid_rows();
    let base_tiles = shape
        .blocks
        .checked_mul(grid_rows.div_ceil(tile_rows))
        .and_then(|v| v.checked_mul(shape.out_per_block.div_ceil(tile_cols)))
        .ok_or_else(overflow)?;
    let split_k = if allow_split_k {
        choose_split_k(shape, tiling, base_tiles, caps, site.tiling_pin().is_some())
    } else {
        1
    };
    let tiles = base_tiles.checked_mul(split_k).ok_or_else(overflow)?;
    let k_per_tile = if split_k > 1 {
        shape.k.div_ceil(split_k)
    } else {
        shape.k
    };
    let mut per_dispatch = tiles_per_dispatch(
        tiles,
        tile_rows * tile_cols,
        k_per_tile,
        tiling.schedule(),
        caps,
    );
    if let Some(ceiling) = caps.known_miscompiles.tiled_gemm_max_workgroups {
        per_dispatch = per_dispatch.min((ceiling as usize).saturating_sub(1).max(1));
    }
    let per_dispatch = wave_aligned_chunk(
        tiles,
        per_dispatch,
        caps.compute_units.known().map_or(1, |units| units as usize),
        caps.max_grid[0].max(1) as usize,
    );
    let extents = [shape.k, shape.out_per_block, grid_rows]
        .into_iter()
        .map(|extent| u32::try_from(extent).map_err(|_| overflow()))
        .collect::<Result<Vec<_>, _>>()?;
    let split_k_u32 = u32::try_from(split_k).map_err(|_| overflow())?;
    let dispatches = (0..tiles)
        .step_by(per_dispatch.max(1))
        .map(|offset| {
            let count = (tiles - offset).min(per_dispatch);
            let FoldedTileGrid { x_groups, grid } =
                folded_tile_grid(site, count, tiling.workgroup_lanes(), caps)?;
            let offset = u32::try_from(offset).map_err(|_| overflow())?;
            let mut meta = extents.clone();
            meta.extend([x_groups, offset]);
            if split_k > 1 {
                meta.push(split_k_u32);
            }
            Ok(TiledDispatch { grid, meta })
        })
        .collect::<Result<Vec<_>, PlanError>>()?;
    Ok((tiling, split_k, dispatches))
}

/// The refusal of a narrowed read at a schedule that has no matrix unit (a serial or scalar body, a GEMV
/// with no matrix-unit alternative): it would round for no speed (POOT-1476).
pub(super) fn refuse_unless_exact(
    site: Site<'_>,
    precision: OperandPrecision,
) -> Result<(), PlanError> {
    if precision.is_exact() {
        Ok(())
    } else {
        Err(site.refuse(Capability::NoMatrixUnitSchedule))
    }
}

/// How many tiles of a tiled contraction one dispatch covers: all of them on a device with no watchdog
/// budget, else as many as keep a dispatch within the schedule's multiply-accumulate budget
/// ([`poot_target::WatchdogBudget::fragment_tiled_work`] for matrix-unit `Schedule::FragmentTiled`,
/// [`poot_target::WatchdogBudget::packed_tiled_work`] for scalar `Schedule::RegisterTiled`; one tile is
/// `tile_outputs * k` MACs, `tile_outputs` the outputs one workgroup computes), and at least one; a chunk that
/// folds is whole rows of the X grid.
pub(super) fn tiles_per_dispatch(
    tiles: usize,
    tile_outputs: usize,
    k: usize,
    schedule: poot_kernelgen::Schedule,
    caps: &DeviceCaps,
) -> usize {
    let Some(budget) = caps.watchdog_budget else {
        return tiles;
    };
    let work_budget = match schedule {
        poot_kernelgen::Schedule::FragmentTiled { .. } => budget.fragment_tiled_work,
        _ => budget.packed_tiled_work,
    };
    let per_tile = (tile_outputs * k).max(1) as u64;
    let within_budget = usize::try_from(work_budget / per_tile)
        .unwrap_or(usize::MAX)
        .clamp(1, tiles.max(1));
    // A chunk that folds onto several grid rows is a whole number of them: the folded grid launches full rows,
    // and a partial one would launch (and redo) the next chunk's first tiles.
    let row = caps.max_grid[0].max(1) as usize;
    if within_budget < tiles && within_budget > row {
        within_budget - within_budget % row
    } else {
        within_budget
    }
}

/// The tiles per dispatch of a launch of `tiles` that may carry at most `max_per_dispatch`: the bound rounded down to
/// whole waves of the device's `units` compute units, which run one tile each. A dispatch of 50 tiles on 40 units
/// takes two waves, the second one 10 tiles wide, and the dispatch after it starts only when that wave ends; 40 + 40
/// takes the same two waves with both full, so the split that fills every wave but the last costs the least. A
/// bound within one wave, or a chunk that folds onto several grid rows of `row` tiles (a whole number of them, see
/// [`tiles_per_dispatch`]), is left as it is.
pub(super) fn wave_aligned_chunk(
    tiles: usize,
    max_per_dispatch: usize,
    units: usize,
    row: usize,
) -> usize {
    let units = units.max(1);
    if max_per_dispatch >= tiles || max_per_dispatch <= units {
        return max_per_dispatch;
    }
    let aligned = max_per_dispatch - max_per_dispatch % units;
    if aligned > row {
        max_per_dispatch
    } else {
        aligned
    }
}

/// What a dense register-tiled contraction computes besides its launch: the weight's storage, the f32 `epilogue`
/// applied to each output before its store, how the operands are read and the fragment dtype the activation is
/// stored in when the planner stored it narrow.
pub(super) struct DenseTiledBody {
    pub(super) weight: kg::DenseTiledWeight,
    pub(super) epilogue: Option<kg::Epilogue>,
    pub(super) precision: OperandPrecision,
    pub(super) activation_stored: Option<FragmentDtype>,
}

impl DenseTiledBody {
    /// The body over the f32 `[K, N]` weight, which reads its activation as stored.
    pub(super) fn f32_kn(epilogue: Option<kg::Epilogue>, precision: OperandPrecision) -> Self {
        Self {
            weight: kg::DenseTiledWeight::KnF32,
            epilogue,
            precision,
            activation_stored: None,
        }
    }
}

/// Plan an `M > 1` dense contraction over `weight` as the register-tiled GEMM ([`register_tiled_launch`]), with
/// `epilogue` (f32) applied to each output before its store: one generated request per dispatch, a split plan when
/// the launch is several.
pub(super) fn dense_tiled_plan(
    site: Site<'_>,
    backend: Backend,
    caps: &DeviceCaps,
    shape: kg::TiledShape,
    body: DenseTiledBody,
) -> Result<Planned, PlanError> {
    let DenseTiledBody {
        weight,
        epilogue,
        precision,
        activation_stored,
    } = body;
    let (tiling, split_k, dispatches) = register_tiled_launch_split_k(site, shape, caps)?;
    // Longest element count bound to any parameter of the dispatch: activation, output (or Split-K partial
    // scratch), packed/unpacked weight, epilogue leaves (at most `out_elems` by broadcast), or metadata.
    let blocks = shape.blocks as u64;
    let act_elems = blocks
        .saturating_mul(shape.m_per_block as u64)
        .saturating_mul(shape.k as u64);
    let out_elems = blocks
        .saturating_mul(shape.m_per_block as u64)
        .saturating_mul(shape.out_per_block as u64);
    let partial_elems = out_elems.saturating_mul(split_k as u64);
    let weight_elems = blocks
        .saturating_mul(shape.out_per_block as u64)
        .saturating_mul(shape.k as u64);
    let weight_binding = match weight {
        kg::DenseTiledWeight::Nk(storage)
            if storage == poot_target::BufferStorage::bf16_packed()
                || storage == poot_target::BufferStorage::f16_packed() =>
        {
            weight_elems.div_ceil(2)
        }
        _ => weight_elems,
    };
    let longest = act_elems.max(partial_elems).max(weight_binding).max(6);
    if split_k > 1 {
        let out_numel = shape.blocks * shape.m_per_block * shape.out_per_block;
        let scratch = ScratchId::new(0);
        let stage_one_binding = Binding::new(
            vec![Source::Operand(0), Source::Operand(1)],
            Sink::Scratch(scratch),
        );
        let mut stages: Vec<PlannedDispatch> = dispatches
            .into_iter()
            .map(|TiledDispatch { grid, meta }| {
                let request = KernelRequest::Contraction(ContractionSpec::DenseTiled(
                    kg::DenseTiledContraction {
                        weight,
                        schedule: tiling.schedule(),
                        epilogue: None,
                        grid,
                        meta,
                        precision,
                        activation_stored,
                    },
                ));
                Ok(
                    Planned::generated_dispatch_bounded(site, request, backend, caps, longest)?
                        .bound(stage_one_binding.clone()),
                )
            })
            .collect::<Result<Vec<_>, PlanError>>()?;
        stages.push(split_k_reduce_dispatch(
            site,
            out_numel,
            split_k,
            epilogue.as_ref(),
            2,
            backend,
            caps,
        )?);
        return Planned::pipeline(
            stages,
            vec![ScratchDecl::new(
                poot_target::BufferStorage::f32(),
                split_k * out_numel,
            )],
        );
    }
    planned_dispatches_bounded(
        site,
        backend,
        caps,
        dispatches,
        longest,
        |TiledDispatch { grid, meta }| {
            KernelRequest::Contraction(ContractionSpec::DenseTiled(kg::DenseTiledContraction {
                weight,
                schedule: tiling.schedule(),
                epilogue: epilogue.clone(),
                grid,
                meta,
                precision,
                activation_stored,
            }))
        },
    )
}

/// One generated request per dispatch: the plain plan of one, or a split plan of several.
pub(super) fn planned_dispatches(
    site: Site<'_>,
    backend: Backend,
    caps: &DeviceCaps,
    dispatches: Vec<TiledDispatch>,
    request: impl Fn(TiledDispatch) -> KernelRequest,
) -> Result<Planned, PlanError> {
    match <[TiledDispatch; 1]>::try_from(dispatches) {
        Ok([dispatch]) => Planned::generated(site, request(dispatch), backend, caps),
        Err(dispatches) => Planned::split(
            dispatches
                .into_iter()
                .map(|dispatch| Planned::generated_dispatch(site, request(dispatch), backend, caps))
                .collect::<Result<Vec<_>, _>>()?,
        ),
    }
}

/// [`planned_dispatches`] with the longest bound element count `longest` so `build` can narrow index math.
fn planned_dispatches_bounded(
    site: Site<'_>,
    backend: Backend,
    caps: &DeviceCaps,
    dispatches: Vec<TiledDispatch>,
    longest: u64,
    request: impl Fn(TiledDispatch) -> KernelRequest,
) -> Result<Planned, PlanError> {
    match <[TiledDispatch; 1]>::try_from(dispatches) {
        Ok([dispatch]) => {
            Planned::generated_bounded(site, request(dispatch), backend, caps, longest)
        }
        Err(dispatches) => Planned::split(
            dispatches
                .into_iter()
                .map(|dispatch| {
                    Planned::generated_dispatch_bounded(
                        site,
                        request(dispatch),
                        backend,
                        caps,
                        longest,
                    )
                })
                .collect::<Result<Vec<_>, _>>()?,
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::wave_aligned_chunk;

    /// A split launch fills every wave of every dispatch but the last: the bound rounds down to whole waves of the
    /// device's units, and a launch within its bound or a bound within one wave is not touched. Mutation: return
    /// `max_per_dispatch` for a split; the first row goes red.
    #[test]
    fn a_split_launch_fills_whole_waves_per_dispatch() {
        assert_eq!(
            wave_aligned_chunk(80, 50, 40, 65_535),
            40,
            "50 + 30 becomes 40 + 40"
        );
        assert_eq!(
            wave_aligned_chunk(320, 50, 40, 65_535),
            40,
            "eight full waves"
        );
        assert_eq!(wave_aligned_chunk(304, 190, 40, 65_535), 160, "160 + 144");
        assert_eq!(
            wave_aligned_chunk(7, 7, 40, 65_535),
            7,
            "under the bound: one dispatch"
        );
        assert_eq!(
            wave_aligned_chunk(100, 30, 40, 65_535),
            30,
            "a bound inside one wave"
        );
    }

    /// A chunk that folds onto several grid rows is a whole number of them, so the wave rounding gives way to the
    /// row. Mutation: drop the row guard; 280 tiles fold onto two and four fifths rows and this row goes red.
    #[test]
    fn a_folded_chunk_stays_whole_grid_rows() {
        assert_eq!(
            wave_aligned_chunk(700, 300, 40, 100),
            300,
            "280 would end mid-row"
        );
        assert_eq!(
            wave_aligned_chunk(700, 200, 40, 100),
            200,
            "200 is whole rows and whole waves"
        );
    }
}
