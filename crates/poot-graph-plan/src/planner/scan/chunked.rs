//! Chunkwise `C = 64` UT/WY matrix-unit lowering for `OpKind::Scan(DeltaRule)` (POOT-1761).
//!
//! When `len >= 64` and `32 <= dim <= 128` on a multi-wave matrix-unit GPU target under
//! `MatmulPrecision::Narrow`, this lowers a delta-rule scan to a constant 3-dispatch
//! `Planned::pipeline` of fused `256`-lane matrix-fragment (`Statement::WmmaMma`) kernels over two
//! scratch buffers:
//! - [`DeltaChunkStage::WyPrep`] (`TriMask::Strict`): Hillis-Steele cumulative log-decay,
//!   `KK = K @ K^T`, `256`-lane Block-Schur `16 -> 32 -> 64` UT/WY solver, and
//!   `v_pseudo = (T - I) @ (beta * V) + (beta * V)` +
//!   `k_cumdecay = (T - I) @ (beta * A * K) + (beta * A * K)`;
//! - [`DeltaChunkStage::StateCarry`]: single-launch persistent inter-chunk state carry over all
//!   `r = 0..n_chunks` with `S [D, bv]` resident in `F32` matrix-fragment registers, executing
//!   `k_cumdecay @ S`, `((Q / sqrt(D)) * A) @ S`, and FP16-residual-split `k_gdiff^T @ v_new` on
//!   hardware matrix units;
//! - [`DeltaChunkStage::ChunkOut`] (`TriMask::Inclusive`): `QK = Q @ K^T`, causal decay score
//!   masking, `o = masked_scores @ v_new + inter`, and trailing `s_final` pack into `Sink::Out`.
//!
//! Short sequences (`len < 64`), unsupported head widths (`dim < 32` or `dim > 128`),
//! `MatmulPrecision::Exact`, single-wave / non-matrix-unit targets, or devices whose subgroup /
//! scratch / grid / LDS limits do not fit fall back cleanly to streaming `ScanKernel::DeltaRule`.

use poot_graph_ir::{FragmentDtype, MatmulPrecision, ScanLayout, ScanOutput, ScanQkRepeat};
use poot_kernel_ir::COLLECTIVE_LANES;
use poot_kernelgen::{
    DELTA_CHUNK_MAX_DIM, DELTA_CHUNK_MIN_LDS_BYTES, DELTA_CHUNK_MIN_WORKGROUP, DELTA_CHUNK_SIZE,
    DeltaChunkSpec, DeltaChunkStage, KernelRequest, TriMask,
};
use poot_target::{
    Backend, BufferStorage, DeviceCaps, FragmentLayout, FragmentShape, Queried, SubgroupSupport,
};

use crate::planner::{Planned, PlannedDispatch};
use crate::refusal::Site;
use crate::types::{Binding, ScratchDecl, ScratchId, Sink, Source};
use crate::{PlanError, PlanError::Refused};

/// Minimum head width `D` for chunkwise matrix lowering: two `M16N16K16` fragment edges (32),
/// below which streaming `ScanKernel::DeltaRule` has negligible per-token row work and avoids
/// narrow-dim F16 rounding amplification.
const MIN_CHUNKED_DIM: usize = 32;

/// Select the multi-wave matrix-unit fragment `(dtype, layout)` on `caps` (`F16` preferred over
/// `Bf16`), or `None` if `caps` lacks a multi-wave `M16N16K16` matrix unit or compatible
/// `COLLECTIVE_LANES` subgroup support.
fn chunked_fragment_config(caps: &DeviceCaps) -> Option<(FragmentDtype, FragmentLayout)> {
    match caps.subgroup {
        Queried::Known(SubgroupSupport::Present { min_size, max_size })
            if (min_size..=max_size).contains(&COLLECTIVE_LANES) => {}
        _ => return None,
    }
    let units = caps.matrix_units.known()?;
    [FragmentDtype::F16, FragmentDtype::Bf16]
        .into_iter()
        .find_map(|dtype| {
            let config = units.config(dtype)?;
            (config.shape == FragmentShape::M16N16K16
                && config.subgroup == COLLECTIVE_LANES
                && config.waves > 1)
                .then_some((dtype, config.layout))
        })
}

/// Try to lower a `ScanFamily::DeltaRule` equation to the 3-dispatch chunkwise `C = 64` UT/WY
/// matrix-fragment pipeline (supporting `ScanQkRepeat::{None, Grouped, Tiled}` and
/// `ScanOutput::{Packed, SplitY}`). Returns `Ok(None)` when the shape, policy, or device
/// capabilities do not admit the chunkwise pipeline so the caller falls back to streaming
/// `ScanKernel::DeltaRule`.
pub(super) fn try_plan(
    site: Site<'_>,
    layout: &ScanLayout,
    qk_repeat: ScanQkRepeat,
    output: ScanOutput,
    backend: Backend,
    caps: &DeviceCaps,
) -> Result<Option<Planned>, PlanError> {
    let (h, l, d) = (layout.heads, layout.len, layout.width);
    let split_state = match output {
        ScanOutput::Packed => false,
        ScanOutput::SplitY => true,
        ScanOutput::StateOnly => return Ok(None),
    };
    if l < DELTA_CHUNK_SIZE
        || !(MIN_CHUNKED_DIM..=DELTA_CHUNK_MAX_DIM).contains(&d)
        || site.matmul_precision() != MatmulPrecision::Narrow
        || site.tiling_pin().is_some()
        || u64::from(caps.lds_bytes) < DELTA_CHUNK_MIN_LDS_BYTES
        || caps.max_workgroup_size[0] < DELTA_CHUNK_MIN_WORKGROUP
        || caps.max_workgroup_invocations < DELTA_CHUNK_MIN_WORKGROUP
    {
        return Ok(None);
    }
    let Some((dtype, fragment_layout)) = chunked_fragment_config(caps) else {
        return Ok(None);
    };

    let c = DELTA_CHUNK_SIZE;
    let n_chunks = l.div_ceil(c);
    let Some(batches) = h.checked_mul(n_chunks) else {
        return Ok(None);
    };
    let Some(cumlog_elems) = batches.checked_mul(c) else {
        return Ok(None);
    };
    let Some(seq_elems) = cumlog_elems.checked_mul(d) else {
        return Ok(None);
    };
    let Some(state_elems) = h.checked_mul(d).and_then(|hd| hd.checked_mul(d)) else {
        return Ok(None);
    };
    let Some(out_elems) = (if split_state {
        l.checked_mul(h)
            .and_then(|hl| hl.checked_mul(d))
            .map(|y_elems| y_elems.max(state_elems))
    } else {
        l.checked_add(d)
            .and_then(|rows| h.checked_mul(rows))
            .and_then(|hr| hr.checked_mul(d))
    }) else {
        return Ok(None);
    };
    if u32::try_from(n_chunks).is_err() {
        return Ok(None);
    }
    let Some(prep_elems) = seq_elems
        .checked_mul(2)
        .and_then(|two_seq| two_seq.checked_add(cumlog_elems))
    else {
        return Ok(None);
    };
    let Some(carry_elems) = seq_elems
        .checked_mul(2)
        .and_then(|two_seq| two_seq.checked_add(state_elems))
    else {
        return Ok(None);
    };

    let scratch = vec![
        ScratchDecl::new(BufferStorage::f32(), prep_elems), // 0: [v_pseudo; k_cumdecay; cumlog]
        ScratchDecl::new(BufferStorage::f32(), carry_elems), // 1: [v_new; inter; s_final]
    ];
    if scratch
        .iter()
        .any(|decl| decl.bytes() > caps.max_buffer_bytes)
    {
        return Ok(None);
    }

    let s_prep = ScratchId::new(0);
    let s_carry = ScratchId::new(1);

    let build_stage = |stage: DeltaChunkStage,
                       stage_split_state: bool,
                       longest: usize|
     -> Result<Option<PlannedDispatch>, PlanError> {
        let Ok(spec) =
            DeltaChunkSpec::for_caps_with(stage, h, l, d, qk_repeat, stage_split_state, caps)
        else {
            return Ok(None);
        };
        let request = KernelRequest::DeltaChunk(spec);
        match Planned::generated_dispatch_bounded(site, request, backend, caps, longest as u64) {
            Ok(dispatch) => Ok(Some(dispatch)),
            Err(Refused(_)) => Ok(None),
            Err(other) => Err(other),
        }
    };

    let bv = DeltaChunkStage::choose_bv(h, d, fragment_layout, caps);

    let Some(wy_prep) = build_stage(
        DeltaChunkStage::WyPrep {
            dtype,
            layout: fragment_layout,
            mask: TriMask::Strict,
        },
        false,
        prep_elems,
    )?
    else {
        return Ok(None);
    };
    let Some(state_carry) = build_stage(
        DeltaChunkStage::StateCarry {
            dtype,
            layout: fragment_layout,
            bv,
        },
        false,
        prep_elems.max(carry_elems),
    )?
    else {
        return Ok(None);
    };
    let Some(chunk_out) = build_stage(
        DeltaChunkStage::ChunkOut {
            dtype,
            layout: fragment_layout,
            mask: TriMask::Inclusive,
        },
        split_state,
        prep_elems.max(carry_elems).max(out_elems),
    )?
    else {
        return Ok(None);
    };

    let chunk_out_binding = Binding::new(
        vec![
            Source::Operand(0),
            Source::Operand(1),
            Source::Scratch(s_prep),
            Source::Scratch(s_carry),
        ],
        Sink::Out,
    )
    .with_side_writes(usize::from(split_state));

    let dispatches = vec![
        wy_prep.bound(Binding::new(
            vec![
                Source::Operand(1),
                Source::Operand(2),
                Source::Operand(3),
                Source::Operand(4),
            ],
            Sink::Scratch(s_prep),
        )),
        state_carry.bound(Binding::new(
            vec![
                Source::Operand(0),
                Source::Operand(1),
                Source::Operand(5),
                Source::Scratch(s_prep),
            ],
            Sink::Scratch(s_carry),
        )),
        chunk_out.bound(chunk_out_binding),
    ];

    Planned::pipeline(dispatches, scratch).map(Some)
}
