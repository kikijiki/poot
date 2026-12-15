//! Chunkwise `C = 64` UT/WY matrix-unit lowering for `OpKind::Scan(DeltaRule)` (POOT-1761).
//!
//! When `len >= 64` and `dim >= 32` on a multi-wave matrix-unit GPU target under
//! `MatmulPrecision::Narrow`, this lowers a delta-rule scan to a `Planned::pipeline` of:
//! - Batched `Schedule::FragmentTiled` dense tiled contractions (`K @ K^T`, `Q @ K^T`,
//!   `T @ (beta * V)`, `T @ (beta * A * K)`, `[k_cumdecay; Q * A] @ S`, and
//!   `masked_scores @ v_new + inter_out`), covering `>= 75%` of total GDN FLOPs on matrix units;
//! - Generated fused `[64, 64]` intra-chunk Hillis-Steele cumulative log-decay + UT/WY
//!   unit-lower-triangular forward-substitution solver (`TriMask::Strict`) and diagonal-inclusive
//!   output score masking (`TriMask::Inclusive`);
//! - Exact FP32 tiled inter-chunk state carry (`S_next = S * exp(g_last) + k_gdiff^T @ v_new`).
//!
//! Short sequences (`len < 64`), narrow head widths (`dim < 32`), `MatmulPrecision::Exact`,
//! single-wave / non-matrix-unit targets, or devices whose subgroup / scratch / grid / LDS limits
//! do not fit fall back cleanly to streaming `ScanKernel::DeltaRule`.

use poot_graph_ir::{FragmentDtype, MatmulPrecision, OperandPrecision, ScanLayout};
use poot_kernel_ir::{BinOp, COLLECTIVE_LANES, Ty};
use poot_kernelgen::{
    ContractionSpec, DELTA_CHUNK_MIN_LDS_BYTES, DELTA_CHUNK_MIN_WORKGROUP, DELTA_CHUNK_SIZE,
    DeltaChunkSpec, DeltaChunkStage, DenseTiledContraction, DenseTiledWeight, Epilogue,
    EpilogueInput, EpilogueLeaf, EpilogueStep, FloatOp, FusedScalarOp, KernelRequest, Schedule,
    StagedWeight, TiledRows, TiledShape, TriMask, WeightLayout,
};
use poot_target::{Backend, BufferStorage, DeviceCaps, FragmentShape, Queried, SubgroupSupport};

use crate::planner::matmul::{TiledDispatch, register_tiled_launch};
use crate::planner::{Planned, PlannedDispatch};
use crate::refusal::Site;
use crate::types::{Binding, ScratchDecl, ScratchId, Sink, Source};
use crate::{PlanError, PlanError::Refused};

/// Minimum head width `D` for chunkwise matrix lowering: two `M16N16K16` fragment edges (32),
/// below which streaming `ScanKernel::DeltaRule` has negligible per-token row work and avoids
/// narrow-dim F16 rounding amplification.
const MIN_CHUNKED_DIM: usize = 32;

/// Select the multi-wave matrix-unit fragment dtype on `caps` (`F16` preferred over `Bf16`), or
/// `None` if `caps` lacks a multi-wave `M16N16K16` matrix unit or compatible `COLLECTIVE_LANES`
/// subgroup support.
fn chunked_fragment_dtype(caps: &DeviceCaps) -> Option<FragmentDtype> {
    match caps.subgroup {
        Queried::Known(SubgroupSupport::Present { min_size, max_size })
            if (min_size..=max_size).contains(&COLLECTIVE_LANES) => {}
        _ => return None,
    }
    let units = caps.matrix_units.known()?;
    [FragmentDtype::F16, FragmentDtype::Bf16]
        .into_iter()
        .find(|&dtype| {
            units.config(dtype).is_some_and(|config| {
                config.shape == FragmentShape::M16N16K16
                    && config.subgroup == COLLECTIVE_LANES
                    && config.waves > 1
            })
        })
}

/// Try to lower a `ScanFamily::DeltaRule` equation to the chunkwise `C = 64` UT/WY `FragmentTiled`
/// pipeline. Returns `Ok(None)` when the shape, policy, or device capabilities do not admit the
/// chunkwise pipeline so the caller falls back to streaming `ScanKernel::DeltaRule`.
pub(super) fn try_plan(
    site: Site<'_>,
    layout: &ScanLayout,
    backend: Backend,
    caps: &DeviceCaps,
) -> Result<Option<Planned>, PlanError> {
    let (h, l, d) = (layout.heads, layout.len, layout.width);
    if l < DELTA_CHUNK_SIZE
        || d < MIN_CHUNKED_DIM
        || site.matmul_precision() != MatmulPrecision::Narrow
        || site.tiling_pin().is_some()
        || u64::from(caps.lds_bytes) < DELTA_CHUNK_MIN_LDS_BYTES
        || caps.max_workgroup_size[0] < DELTA_CHUNK_MIN_WORKGROUP
        || caps.max_workgroup_invocations < DELTA_CHUNK_MIN_WORKGROUP
    {
        return Ok(None);
    }
    let Some(fragment_dtype) = chunked_fragment_dtype(caps) else {
        return Ok(None);
    };
    let precision = OperandPrecision::Narrow(fragment_dtype);

    let c = DELTA_CHUNK_SIZE;
    let n_chunks = l.div_ceil(c);
    let Some(batches) = h.checked_mul(n_chunks) else {
        return Ok(None);
    };
    let Some(cumlog_elems) = batches.checked_mul(c) else {
        return Ok(None);
    };
    let Some(mat_elems) = cumlog_elems.checked_mul(c) else {
        return Ok(None);
    };
    let Some(seq_elems) = cumlog_elems.checked_mul(d) else {
        return Ok(None);
    };
    let Some(pair_elems) = h.checked_mul(2 * c).and_then(|rows| rows.checked_mul(d)) else {
        return Ok(None);
    };
    let Some(state_elems) = h.checked_mul(d).and_then(|hd| hd.checked_mul(d)) else {
        return Ok(None);
    };
    if l.checked_add(d)
        .and_then(|rows| h.checked_mul(rows))
        .and_then(|hr| hr.checked_mul(d))
        .is_none()
        || u32::try_from(n_chunks).is_err()
    {
        return Ok(None);
    }

    let mut scratch = vec![
        ScratchDecl::new(BufferStorage::f32(), cumlog_elems), // 0: cumlog [B, C]
        ScratchDecl::new(BufferStorage::f32(), mat_elems),    // 1: s_mat_a [B, C, C]
        ScratchDecl::new(BufferStorage::f32(), mat_elems),    // 2: s_mat_b [B, C, C]
        ScratchDecl::new(BufferStorage::f32(), seq_elems),    // 3: s_seq_0 [B, C, D]
        ScratchDecl::new(BufferStorage::f32(), seq_elems),    // 4: s_seq_1 [B, C, D]
        ScratchDecl::new(BufferStorage::f32(), seq_elems),    // 5: s_seq_2 [B, C, D]
        ScratchDecl::new(BufferStorage::f32(), seq_elems),    // 6: s_seq_3 [B, C, D]
        ScratchDecl::new(BufferStorage::f32(), seq_elems),    // 7: s_seq_4 [B, C, D]
        ScratchDecl::new(BufferStorage::f32(), pair_elems),   // 8: s_pair_in [H, 2C, D]
        ScratchDecl::new(BufferStorage::f32(), pair_elems),   // 9: s_pair_out [H, 2C, D]
        ScratchDecl::new(BufferStorage::f32(), state_elems),  // 10: s_ping [H, D, D]
    ];
    let s_pong = if n_chunks > 1 {
        let id = ScratchId::new(scratch.len() as u32);
        scratch.push(ScratchDecl::new(BufferStorage::f32(), state_elems));
        Some(id)
    } else {
        None
    };

    if scratch
        .iter()
        .any(|decl| decl.bytes() > caps.max_buffer_bytes)
    {
        return Ok(None);
    }

    let s_cumlog = ScratchId::new(0);
    let s_mat_a = ScratchId::new(1);
    let s_mat_b = ScratchId::new(2);
    let s_seq_0 = ScratchId::new(3);
    let s_seq_1 = ScratchId::new(4);
    let s_seq_2 = ScratchId::new(5);
    let s_seq_3 = ScratchId::new(6);
    let s_seq_4 = ScratchId::new(7);
    let s_pair_in = ScratchId::new(8);
    let s_pair_out = ScratchId::new(9);
    let s_ping = ScratchId::new(10);

    let mut dispatches: Vec<PlannedDispatch> = Vec::with_capacity(14 + 5 * n_chunks);

    let build_stage = |stage: DeltaChunkStage,
                       chunk_meta: Option<u32>|
     -> Result<Option<PlannedDispatch>, PlanError> {
        let Ok(spec) = DeltaChunkSpec::for_caps(stage, h, l, d, chunk_meta, caps) else {
            return Ok(None);
        };
        let request = KernelRequest::DeltaChunk(spec);
        match Planned::generated_dispatch(site, request, backend, caps) {
            Ok(dispatch) => Ok(Some(dispatch)),
            Err(Refused(_)) => Ok(None),
            Err(other) => Err(other),
        }
    };

    let push_stage = |dispatches: &mut Vec<PlannedDispatch>,
                      stage: DeltaChunkStage,
                      chunk_meta: Option<u32>,
                      reads: Vec<Source>,
                      write: Sink|
     -> Result<bool, PlanError> {
        let Some(dispatch) = build_stage(stage, chunk_meta)? else {
            return Ok(false);
        };
        dispatches.push(dispatch.bound(Binding::new(reads, write)));
        Ok(true)
    };

    let build_fragment_matmul = |weight: DenseTiledWeight,
                                 blocks: usize,
                                 m_per_block: usize,
                                 n: usize,
                                 k: usize,
                                 epilogue: Option<Epilogue>|
     -> Result<Option<Vec<PlannedDispatch>>, PlanError> {
        let shape = TiledShape {
            blocks,
            m_per_block,
            out_per_block: n,
            k,
            layout: match weight {
                DenseTiledWeight::Nk(_) => WeightLayout::Nk,
                DenseTiledWeight::KnF32 => WeightLayout::Kn,
            },
            rows: TiledRows::Dense,
            narrowed: Some(fragment_dtype),
            weight: match weight {
                DenseTiledWeight::Nk(storage) => StagedWeight::of_dense(storage),
                DenseTiledWeight::KnF32 => StagedWeight::Dense {
                    bits: weight.bits(),
                },
            },
            activation_stored: None,
        };
        let (tiling, tiled_dispatches) = match register_tiled_launch(site, shape, caps) {
            Ok(pair) => pair,
            Err(Refused(_)) => return Ok(None),
            Err(other) => return Err(other),
        };
        let schedule = tiling.schedule();
        if !matches!(schedule, Schedule::FragmentTiled { .. }) {
            return Ok(None);
        }
        let mut built = Vec::with_capacity(tiled_dispatches.len());
        for TiledDispatch { grid, meta } in tiled_dispatches {
            let request =
                KernelRequest::Contraction(ContractionSpec::DenseTiled(DenseTiledContraction {
                    weight,
                    schedule,
                    epilogue: epilogue.clone(),
                    grid,
                    meta,
                    precision,
                    activation_stored: None,
                }));
            let dispatch = match Planned::generated_dispatch(site, request, backend, caps) {
                Ok(dispatch) => dispatch,
                Err(Refused(_)) => return Ok(None),
                Err(other) => return Err(other),
            };
            built.push(dispatch);
        }
        Ok(Some(built))
    };

    let push_template = |dispatches: &mut Vec<PlannedDispatch>,
                         template: &[PlannedDispatch],
                         reads: Vec<Source>,
                         write: Sink| {
        for dispatch in template {
            dispatches.push(dispatch.clone().bound(Binding::new(reads.clone(), write)));
        }
    };

    // Phase 1: chunk-parallel cumlog, padding (if L % 64 != 0), KK, UT solve, QK, scaling, T@bv, T@kg_raw.
    if !push_stage(
        &mut dispatches,
        DeltaChunkStage::Cumlog,
        None,
        vec![Source::Operand(3)],
        Sink::Scratch(s_cumlog),
    )? {
        return Ok(None);
    }

    let (q_src, k_src) = if l.is_multiple_of(c) {
        (Source::Operand(0), Source::Operand(1))
    } else {
        let Some(pad_template) = build_stage(DeltaChunkStage::PadSeq, None)? else {
            return Ok(None);
        };
        dispatches.push(pad_template.clone().bound(Binding::new(
            vec![Source::Operand(1)],
            Sink::Scratch(s_seq_0),
        )));
        dispatches.push(pad_template.bound(Binding::new(
            vec![Source::Operand(0)],
            Sink::Scratch(s_seq_1),
        )));
        (Source::Scratch(s_seq_1), Source::Scratch(s_seq_0))
    };

    // Shared [B, 64, D] @ [B, 64, D]^T -> [B, 64, 64] template for KK and QK.
    let Some(score_mm_template) = build_fragment_matmul(
        DenseTiledWeight::Nk(BufferStorage::f32()),
        batches,
        c,
        c,
        d,
        None,
    )?
    else {
        return Ok(None);
    };

    // KK = K @ K^T: [B, 64, D] @ [B, 64, D]^T -> [B, 64, 64]
    push_template(
        &mut dispatches,
        &score_mm_template,
        vec![k_src, k_src],
        Sink::Scratch(s_mat_a),
    );

    // T = (I + tril_strict(beta * decay * KK))^{-1}: [B, 64, 64]
    if !push_stage(
        &mut dispatches,
        DeltaChunkStage::UtSolve {
            mask: TriMask::Strict,
        },
        None,
        vec![
            Source::Scratch(s_mat_a),
            Source::Scratch(s_cumlog),
            Source::Operand(4),
        ],
        Sink::Scratch(s_mat_b),
    )? {
        return Ok(None);
    }

    // QK = Q @ K^T: [B, 64, D] @ [B, 64, D]^T -> [B, 64, 64] (reuses dead s_mat_a)
    push_template(
        &mut dispatches,
        &score_mm_template,
        vec![q_src, k_src],
        Sink::Scratch(s_mat_a),
    );

    // bv = beta * V -> s_seq_0; kg_raw = beta * exp(G) * K -> s_seq_1
    if !push_stage(
        &mut dispatches,
        DeltaChunkStage::ScaleBetaV,
        None,
        vec![Source::Operand(2), Source::Operand(4)],
        Sink::Scratch(s_seq_0),
    )? {
        return Ok(None);
    }
    if !push_stage(
        &mut dispatches,
        DeltaChunkStage::ScaleBetaAK,
        None,
        vec![
            Source::Operand(1),
            Source::Scratch(s_cumlog),
            Source::Operand(4),
        ],
        Sink::Scratch(s_seq_1),
    )? {
        return Ok(None);
    }

    // Residual identity epilogue (`Head + Leaf(0)`) shared by `T @ bv = (T - I) @ bv + bv`,
    // `T @ kg_raw = (T - I) @ kg_raw + kg_raw`, and `o_padded = masked_scores @ v_new + inter_all`.
    let add_op = FloatOp::new(FusedScalarOp::Binary(BinOp::Add))
        .expect("BinOp::Add is a valid float epilogue op");
    let add_seq_epilogue = Epilogue {
        dt: Ty::F32,
        out_shape: vec![batches, c, d],
        leaves: vec![EpilogueLeaf {
            shape: vec![batches, c, d],
            storage: None,
        }],
        steps: vec![EpilogueStep {
            op: add_op,
            inputs: vec![EpilogueInput::Head, EpilogueInput::Leaf(0)],
        }],
        output: EpilogueInput::Step(0),
    };
    let Some(seq_mm_template) = build_fragment_matmul(
        DenseTiledWeight::KnF32,
        batches,
        c,
        d,
        c,
        Some(add_seq_epilogue),
    )?
    else {
        return Ok(None);
    };

    // v_pseudo = (T - I) @ bv + bv -> s_seq_2; k_cumdecay = (T - I) @ kg_raw + kg_raw -> s_seq_3
    push_template(
        &mut dispatches,
        &seq_mm_template,
        vec![
            Source::Scratch(s_mat_b),
            Source::Scratch(s_seq_0),
            Source::Scratch(s_seq_0),
        ],
        Sink::Scratch(s_seq_2),
    );
    push_template(
        &mut dispatches,
        &seq_mm_template,
        vec![
            Source::Scratch(s_mat_b),
            Source::Scratch(s_seq_1),
            Source::Scratch(s_seq_1),
        ],
        Sink::Scratch(s_seq_3),
    );

    // masked_scores = tril_incl * (1/sqrt(D)) * exp(G_i - G_j) * QK -> s_mat_b (dead T)
    if !push_stage(
        &mut dispatches,
        DeltaChunkStage::MaskScores {
            mask: TriMask::Inclusive,
        },
        None,
        vec![Source::Scratch(s_mat_a), Source::Scratch(s_cumlog)],
        Sink::Scratch(s_mat_b),
    )? {
        return Ok(None);
    }

    // qa = (Q / sqrt(D)) * exp(G) -> s_seq_4
    if !push_stage(
        &mut dispatches,
        DeltaChunkStage::ScaleQA,
        None,
        vec![Source::Operand(0), Source::Scratch(s_cumlog)],
        Sink::Scratch(s_seq_4),
    )? {
        return Ok(None);
    }

    // Phase 2: inter-chunk state carry over r = 0..n_chunks.
    // Generate each per-chunk template once so every iteration shares its Arc<Body>.
    // s_seq_0 is reused for v_new_all, s_seq_1 is reused for inter_all.
    let Some(gather_template) = build_stage(DeltaChunkStage::GatherCarryPair, Some(0))? else {
        return Ok(None);
    };
    let Some(pair_mm_template) =
        build_fragment_matmul(DenseTiledWeight::KnF32, h, 2 * c, d, d, None)?
    else {
        return Ok(None);
    };
    let Some(sub_v_new_template) = build_stage(DeltaChunkStage::SubVNew, Some(0))? else {
        return Ok(None);
    };
    let Some(copy_inter_template) = build_stage(DeltaChunkStage::CopyInter, Some(0))? else {
        return Ok(None);
    };
    let Some(state_update_template) = build_stage(DeltaChunkStage::StateUpdate, Some(0))? else {
        return Ok(None);
    };

    for r in 0..n_chunks {
        let r_u32 = r as u32;
        let s_cur = if r == 0 {
            Source::Operand(5)
        } else if r % 2 == 1 {
            Source::Scratch(s_ping)
        } else {
            Source::Scratch(s_pong.expect("n_chunks > 1 allocates s_pong"))
        };
        let s_next = if r % 2 == 0 {
            s_ping
        } else {
            s_pong.expect("n_chunks > 1 allocates s_pong")
        };

        dispatches.push(
            gather_template
                .clone()
                .with_delta_chunk_meta(r_u32)
                .bound(Binding::new(
                    vec![Source::Scratch(s_seq_3), Source::Scratch(s_seq_4)],
                    Sink::Scratch(s_pair_in),
                )),
        );

        // [k_cumdecay_r; qa_r] @ S_cur: [H, 128, D] @ [H, D, D] -> [H, 128, D]
        push_template(
            &mut dispatches,
            &pair_mm_template,
            vec![Source::Scratch(s_pair_in), s_cur],
            Sink::Scratch(s_pair_out),
        );

        dispatches.push(
            sub_v_new_template
                .clone()
                .with_delta_chunk_meta(r_u32)
                .bound(Binding::new(
                    vec![Source::Scratch(s_seq_2), Source::Scratch(s_pair_out)],
                    Sink::Scratch(s_seq_0),
                )),
        );

        dispatches.push(
            copy_inter_template
                .clone()
                .with_delta_chunk_meta(r_u32)
                .bound(Binding::new(
                    vec![Source::Scratch(s_pair_out)],
                    Sink::Scratch(s_seq_1),
                )),
        );

        dispatches.push(
            state_update_template
                .clone()
                .with_delta_chunk_meta(r_u32)
                .bound(Binding::new(
                    vec![
                        s_cur,
                        Source::Operand(1),
                        Source::Scratch(s_cumlog),
                        Source::Scratch(s_seq_0),
                    ],
                    Sink::Scratch(s_next),
                )),
        );
    }

    let s_final = if (n_chunks - 1) % 2 == 0 {
        s_ping
    } else {
        s_pong.expect("n_chunks > 1 allocates s_pong")
    };

    // Phase 3: o_padded = masked_scores @ v_new_all + inter_all -> s_seq_2 (dead v_pseudo)
    push_template(
        &mut dispatches,
        &seq_mm_template,
        vec![
            Source::Scratch(s_mat_b),
            Source::Scratch(s_seq_0),
            Source::Scratch(s_seq_1),
        ],
        Sink::Scratch(s_seq_2),
    );

    // Pack unpadded output rows [0..L] and final state rows [L..L+D] into Sink::Out.
    if !push_stage(
        &mut dispatches,
        DeltaChunkStage::PackOutput,
        None,
        vec![Source::Scratch(s_seq_2), Source::Scratch(s_final)],
        Sink::Out,
    )? {
        return Ok(None);
    }

    Planned::pipeline(dispatches, scratch).map(Some)
}
