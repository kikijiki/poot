//! The streaming scan kernel (POOT-634) on the kernel-IR reference interpreter, no GPU: both recurrences
//! against the plain token-by-token reference, and a body whose size does not depend on the sequence length.
//! Every row builds its body through `generate`, the one seam the planner uses.
//!
//! Mutations (applied once to `scan.rs`, observed red, restored): drop the final-state publish; unroll the
//! sequence loop.

use std::num::NonZeroUsize;

use poot_graph_ir::ScanFamily;
use poot_graph_ir::test_support::scan::{ScanFixture, ScanInputs};
use poot_kernel_ir::Terminator;
use poot_kernel_ir::interp::{Buffer, run};
use poot_kernelgen::{
    BodyLimits, DELTA_CHUNK_SIZE, DeltaChunkSpec, DeltaChunkStage, KernelGenError, KernelRequest,
    ScanKernel, ScanSpec, TriMask, generate,
};
use poot_test_util::assert_close;

fn limits(max_instructions: usize) -> BodyLimits {
    BodyLimits {
        max_instructions: NonZeroUsize::new(max_instructions).unwrap(),
        max_locals: NonZeroUsize::new(1 << 18).unwrap(),
    }
}

/// A request for `state_cols` state columns per workgroup, each shared by `row_split` lanes.
fn spec(fixture: &ScanFixture, state_cols: usize, row_split: usize) -> ScanSpec {
    ScanSpec {
        kernel: match fixture.family {
            ScanFamily::DeltaRule => ScanKernel::DeltaRule,
            ScanFamily::Kda => ScanKernel::Kda,
            ScanFamily::Ssd => ScanKernel::Ssd,
        },
        heads: fixture.heads,
        len: fixture.len,
        rows: fixture.state_rows_of(),
        width: fixture.width,
        cols: state_cols * row_split,
        row_split,
    }
}

/// Run the launch over one packed result buffer (NaN to begin with, so a row nobody wrote fails), and return
/// `(y, s_out)`.
fn interpret(fixture: &ScanFixture, state_cols: usize, row_split: usize) -> (Vec<f32>, Vec<f32>) {
    let inputs = fixture.inputs(17);
    let rows = fixture.state_rows_of();
    let packed_len = fixture.heads * (fixture.len + rows) * fixture.width;
    let mut buffers: Vec<Buffer> = inputs
        .operands
        .iter()
        .map(|o| Buffer::from_f32s(o))
        .collect();
    buffers.push(Buffer::from_f32s(&vec![f32::NAN; packed_len]));
    {
        let spec = spec(fixture, state_cols, row_split);
        let lanes = state_cols * row_split;
        let generated = generate(
            &KernelRequest::Scan(spec.clone()),
            &poot_test_util::device_caps::wgpu_rdna3_igpu(),
            &limits(1 << 16),
        )
        .expect("the scan request generates");
        assert_eq!(generated.body.workgroup_size, [lanes as u32, 1, 1]);
        let grid = generated.launch.grid;
        run(
            &generated.body,
            [grid[0] / lanes as u32, grid[1], grid[2]],
            &mut buffers,
        )
        .unwrap();
    }
    let packed = buffers.last().unwrap().to_f32s().unwrap();
    let (mut y, mut s) = (Vec::new(), Vec::new());
    for head in packed.chunks(((fixture.len + rows) * fixture.width).max(1)) {
        let (head_y, head_s) = head.split_at(fixture.len * fixture.width);
        y.extend_from_slice(head_y);
        s.extend_from_slice(head_s);
    }
    (y, s)
}

fn fixtures() -> [ScanFixture; 8] {
    [
        ScanFixture::delta_rule(3, 9, 6, 4),
        ScanFixture::delta_rule(2, 5, 8, 4),
        ScanFixture::kda(3, 9, 6),
        ScanFixture::kda(2, 7, 8),
        ScanFixture::ssd(3, 9, 6, 5, 4),
        ScanFixture::ssd(2, 5, 8, 3, 4),
        // Eight state rows: every split of 1, 2, 4 and 8 divides them. `width` 6 leaves a partial column
        // block for the 4- and 16-column workgroups.
        ScanFixture::delta_rule(2, 7, 8, 4),
        ScanFixture::ssd(2, 3, 6, 8, 4),
    ]
}

/// The row splits that divide `fixture`'s state rows.
fn splits(fixture: &ScanFixture) -> impl Iterator<Item = usize> {
    let rows = fixture.state_rows_of();
    [1usize, 2, 4, 8]
        .into_iter()
        .filter(move |s| rows.is_multiple_of(*s))
}

/// Every output and carried-state element of one launch over the whole sequence matches the independent
/// recurrence, with workgroups narrower than the head width (a partial last column block) and wider.
#[test]
fn one_launch_matches_the_reference() {
    for fixture in fixtures() {
        let (want_y, want_s) = fixture.reference(&fixture.inputs(17));
        for cols in [1, 4, 16] {
            for split in splits(&fixture) {
                let (y, s) = interpret(&fixture, cols.min(fixture.width), split);
                assert_close(&y, &want_y, 2e-5);
                assert_close(&s, &want_s, 2e-5);
            }
        }
    }
}

/// The body is the same size at every sequence length, within a declared limit; a limit below it refuses
/// with a typed error rather than returning an oversized body. Held for every split: a shared-column body is
/// admitted by the same budget as an unsplit one, never past it.
#[test]
fn the_body_does_not_grow_with_the_sequence_and_obeys_its_limit() {
    for base in fixtures() {
        for split in splits(&base) {
            let size = |len: usize| {
                let fixture = ScanFixture { len, ..base };
                let request = KernelRequest::Scan(spec(&fixture, 4, split));
                let generated = generate(
                    &request,
                    &poot_test_util::device_caps::wgpu_rdna3_igpu(),
                    &limits(768),
                )
                .unwrap_or_else(|e| {
                    panic!(
                        "{:?} split {split} L={len}: the body must fit 768 instructions: {e}",
                        base.family
                    )
                });
                generated
                    .body
                    .blocks
                    .iter()
                    .map(|b| b.statements.len() + 1)
                    .sum::<usize>()
            };
            let sizes = [size(8), size(512), size(65_536)];
            assert!(
                sizes.windows(2).all(|w| w[0] == w[1]),
                "{:?} split {split}: body instructions at L=8, 512, 65536 are {sizes:?}",
                base.family
            );
            let tiny = generate(
                &KernelRequest::Scan(spec(&base, 4, split)),
                &poot_test_util::device_caps::wgpu_rdna3_igpu(),
                &limits(sizes[0] - 1),
            );
            assert!(
                matches!(tiny, Err(KernelGenError::BodyLimit { .. })),
                "{:?} split {split}: {tiny:?}",
                base.family
            );
        }
    }
}

/// What a schedule costs in synchronization: an unsplit launch has no barrier and one workgroup array (the
/// state), a split one two barriers per delta-rule token and one per SSD token, and the array of partial
/// sums. A column shared by lanes without its barrier would read other lanes' stale partials.
#[test]
fn a_split_adds_its_barriers_and_an_unsplit_launch_has_none() {
    for fixture in fixtures() {
        for split in splits(&fixture) {
            let request = KernelRequest::Scan(spec(&fixture, 4, split));
            let body = generate(
                &request,
                &poot_test_util::device_caps::wgpu_rdna3_igpu(),
                &limits(1 << 16),
            )
            .expect("the scan request generates")
            .body;
            let barriers = body
                .blocks
                .iter()
                .filter(|block| matches!(block.terminator, Terminator::Barrier { .. }))
                .count();
            let (want_barriers, want_arrays) = match (split, fixture.family) {
                (1, _) => (0, 1),
                (_, ScanFamily::DeltaRule | ScanFamily::Kda) => (2, 2),
                (_, ScanFamily::Ssd) => (1, 2),
            };
            assert_eq!(
                (barriers, body.workgroup_locals.len()),
                (want_barriers, want_arrays),
                "{:?} split {split}: barriers and workgroup arrays",
                fixture.family
            );
        }
    }
}

fn run_delta_chunk(spec: &DeltaChunkSpec, reads: &[&[f32]], out_len: usize) -> Vec<f32> {
    let caps = poot_test_util::device_caps::vulkan_rdna3_igpu();
    let generated = generate(
        &KernelRequest::DeltaChunk(spec.clone()),
        &caps,
        &limits(1 << 16),
    )
    .unwrap_or_else(|e| panic!("generate {:?}: {e}", spec.stage));
    let mut buffers: Vec<Buffer> = reads.iter().map(|s| Buffer::from_f32s(s)).collect();
    if let Some(meta) = &generated.launch.meta {
        buffers.push(Buffer::from_u32s(meta));
    }
    buffers.push(Buffer::from_f32s(&vec![f32::NAN; out_len]));
    let wg = generated.body.workgroup_size[0];
    let grid = generated.launch.grid;
    run(
        &generated.body,
        [grid[0] / wg, grid[1], grid[2]],
        &mut buffers,
    )
    .unwrap_or_else(|e| panic!("interpret {:?}: {e}", spec.stage));
    buffers.last().unwrap().to_f32s().unwrap()
}

fn run_delta_chunk_into(spec: &DeltaChunkSpec, reads: &[&[f32]], out: &mut [f32]) {
    let caps = poot_test_util::device_caps::vulkan_rdna3_igpu();
    let generated = generate(
        &KernelRequest::DeltaChunk(spec.clone()),
        &caps,
        &limits(1 << 16),
    )
    .unwrap_or_else(|e| panic!("generate {:?}: {e}", spec.stage));
    let mut buffers: Vec<Buffer> = reads.iter().map(|s| Buffer::from_f32s(s)).collect();
    if let Some(meta) = &generated.launch.meta {
        buffers.push(Buffer::from_u32s(meta));
    }
    buffers.push(Buffer::from_f32s(out));
    let wg = generated.body.workgroup_size[0];
    let grid = generated.launch.grid;
    run(
        &generated.body,
        [grid[0] / wg, grid[1], grid[2]],
        &mut buffers,
    )
    .unwrap_or_else(|e| panic!("interpret {:?}: {e}", spec.stage));
    let written = buffers.last().unwrap().to_f32s().unwrap();
    out.copy_from_slice(&written);
}

fn batched_matmul_nt(
    a: &[f32],
    b: &[f32],
    batches: usize,
    m: usize,
    k: usize,
    n: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; batches * m * n];
    for batch in 0..batches {
        let a_b = &a[batch * m * k..(batch + 1) * m * k];
        let b_b = &b[batch * n * k..(batch + 1) * n * k];
        let o_b = &mut out[batch * m * n..(batch + 1) * m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f32;
                for kk in 0..k {
                    acc += a_b[i * k + kk] * b_b[j * k + kk];
                }
                o_b[i * n + j] = acc;
            }
        }
    }
    out
}

fn batched_matmul_nn(
    a: &[f32],
    b: &[f32],
    batches: usize,
    m: usize,
    k: usize,
    n: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; batches * m * n];
    for batch in 0..batches {
        let a_b = &a[batch * m * k..(batch + 1) * m * k];
        let b_b = &b[batch * k * n..(batch + 1) * k * n];
        let o_b = &mut out[batch * m * n..(batch + 1) * m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f32;
                for kk in 0..k {
                    acc += a_b[i * k + kk] * b_b[kk * n + j];
                }
                o_b[i * n + j] = acc;
            }
        }
    }
    out
}

fn run_chunked_pipeline_interp(
    fixture: &ScanFixture,
    solve_mask: TriMask,
    score_mask: TriMask,
) -> (Vec<f32>, Vec<f32>) {
    let inputs = fixture.inputs(19);
    run_chunked_pipeline_interp_with_inputs(fixture, &inputs, solve_mask, score_mask)
}

fn run_chunked_pipeline_interp_with_inputs(
    fixture: &ScanFixture,
    inputs: &ScanInputs,
    solve_mask: TriMask,
    score_mask: TriMask,
) -> (Vec<f32>, Vec<f32>) {
    let (q, k, v, g, beta, s_in) = (
        &inputs.operands[0],
        &inputs.operands[1],
        &inputs.operands[2],
        &inputs.operands[3],
        &inputs.operands[4],
        &inputs.operands[5],
    );
    let (h, l, d) = (fixture.heads, fixture.len, fixture.width);
    let c = DELTA_CHUNK_SIZE;
    let nc = l.div_ceil(c);
    let b = h * nc;
    let mk = |stage, chunk_meta| {
        DeltaChunkSpec::for_caps(
            stage,
            h,
            l,
            d,
            chunk_meta,
            &poot_test_util::device_caps::vulkan_rdna3_igpu(),
        )
        .unwrap()
    };

    let cumlog = run_delta_chunk(&mk(DeltaChunkStage::Cumlog, None), &[g], b * c);
    let (q_buf, k_buf) = if l % c == 0 {
        (q.clone(), k.clone())
    } else {
        (
            run_delta_chunk(&mk(DeltaChunkStage::PadSeq, None), &[q], b * c * d),
            run_delta_chunk(&mk(DeltaChunkStage::PadSeq, None), &[k], b * c * d),
        )
    };
    let kk = batched_matmul_nt(&k_buf, &k_buf, b, c, d, c);
    let t_mat = run_delta_chunk(
        &mk(DeltaChunkStage::UtSolve { mask: solve_mask }, None),
        &[&kk, &cumlog, beta],
        b * c * c,
    );
    let qk = batched_matmul_nt(&q_buf, &k_buf, b, c, d, c);
    let bv = run_delta_chunk(
        &mk(DeltaChunkStage::ScaleBetaV, None),
        &[v, beta],
        b * c * d,
    );
    let kg_raw = run_delta_chunk(
        &mk(DeltaChunkStage::ScaleBetaAK, None),
        &[k, &cumlog, beta],
        b * c * d,
    );
    let vp_corr = batched_matmul_nn(&t_mat, &bv, b, c, c, d);
    let v_pseudo: Vec<f32> = vp_corr.iter().zip(&bv).map(|(a, b)| a + b).collect();
    let kcd_corr = batched_matmul_nn(&t_mat, &kg_raw, b, c, c, d);
    let k_cumdecay: Vec<f32> = kcd_corr.iter().zip(&kg_raw).map(|(a, b)| a + b).collect();
    let masked_scores = run_delta_chunk(
        &mk(DeltaChunkStage::MaskScores { mask: score_mask }, None),
        &[&qk, &cumlog],
        b * c * c,
    );
    let qa = run_delta_chunk(
        &mk(DeltaChunkStage::ScaleQA, None),
        &[q, &cumlog],
        b * c * d,
    );

    let mut v_new_all = vec![f32::NAN; b * c * d];
    let mut inter_all = vec![f32::NAN; b * c * d];
    let mut s_cur = s_in.clone();
    for r in 0..nc {
        let pair_in = run_delta_chunk(
            &mk(DeltaChunkStage::GatherCarryPair, Some(r as u32)),
            &[&k_cumdecay, &qa],
            h * 2 * c * d,
        );
        let pair_out = batched_matmul_nn(&pair_in, &s_cur, h, 2 * c, d, d);
        run_delta_chunk_into(
            &mk(DeltaChunkStage::SubVNew, Some(r as u32)),
            &[&v_pseudo, &pair_out],
            &mut v_new_all,
        );
        run_delta_chunk_into(
            &mk(DeltaChunkStage::CopyInter, Some(r as u32)),
            &[&pair_out],
            &mut inter_all,
        );
        s_cur = run_delta_chunk(
            &mk(DeltaChunkStage::StateUpdate, Some(r as u32)),
            &[&s_cur, k, &cumlog, &v_new_all],
            h * d * d,
        );
    }

    let intra = batched_matmul_nn(&masked_scores, &v_new_all, b, c, c, d);
    let o_padded: Vec<f32> = intra.iter().zip(&inter_all).map(|(a, b)| a + b).collect();
    let packed = run_delta_chunk(
        &mk(DeltaChunkStage::PackOutput, None),
        &[&o_padded, &s_cur],
        h * (l + d) * d,
    );
    let (mut y, mut s) = (Vec::new(), Vec::new());
    for head in packed.chunks((l + d) * d) {
        let (head_y, head_s) = head.split_at(l * d);
        y.extend_from_slice(head_y);
        s.extend_from_slice(head_s);
    }
    (y, s)
}

/// POOT-1761: all 12 chunkwise `C = 64` UT/WY delta-rule stages agree with the independent
/// token-by-token reference on exact multiples (`L = 64`), padded tails (`L = 100`), and
/// non-tile-aligned head dims (`D = 20`); swapping `TriMask::Strict` and `TriMask::Inclusive`
/// fails parity.
#[test]
fn delta_chunk_pipeline_matches_reference_and_rejects_swapped_masks() {
    for (heads, len, dim) in [(2, 64, 16), (2, 100, 16), (2, 100, 20)] {
        let fixture = ScanFixture::delta_rule(heads, len, dim, DELTA_CHUNK_SIZE);
        let (want_y, want_s) = fixture.reference(&fixture.inputs(19));
        let (y, s) = run_chunked_pipeline_interp(&fixture, TriMask::Strict, TriMask::Inclusive);
        assert_close(&y, &want_y, 2e-5);
        assert_close(&s, &want_s, 2e-5);
    }
    // Red mutation check: swapping Strict and Inclusive masks must break parity.
    let fixture = ScanFixture::delta_rule(2, 64, 16, DELTA_CHUNK_SIZE);
    let (want_y, want_s) = fixture.reference(&fixture.inputs(19));
    let (bad_y, bad_s) = run_chunked_pipeline_interp(&fixture, TriMask::Inclusive, TriMask::Strict);
    let y_err = poot_test_util::max_abs_error(&bad_y, &want_y);
    let s_err = poot_test_util::max_abs_error(&bad_s, &want_s);
    assert!(
        y_err > 1e-2 && s_err > 1e-2,
        "swapped masks must visibly diverge: y_err={y_err:.2e}, s_err={s_err:.2e}"
    );
}

#[test]
fn delta_chunk_folds_x_groups_without_u32_thread_wrap() {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};

    let mut huge_caps = poot_test_util::device_caps::default_caps_for(poot_target::Backend::Nvptx);
    huge_caps.max_grid = [u32::MAX, 65_535, 1];
    // 256 * 1024 * 64 * 256 / 256 = 16_777_216 workgroups (1 << 24); * 256 threads == 2^32,
    // which would overflow u32 unless max_x is clamped to u32::MAX / lanes.
    let spec =
        DeltaChunkSpec::for_caps(DeltaChunkStage::PadSeq, 256, 65_536, 256, None, &huge_caps)
            .expect("large flat launch folds cleanly onto Y");
    assert_eq!(spec.workgroups(), 1usize << 24);
    assert!(spec.x_groups <= (u32::MAX / 256) as usize);
    let generated = generate(
        &KernelRequest::DeltaChunk(spec.clone()),
        &huge_caps,
        &limits(1 << 16),
    )
    .expect("generate folded kernel");
    assert_eq!(generated.launch.grid[0], (spec.x_groups * 256) as u32);
    assert!(generated.launch.grid[1] >= 2);

    // Differing max_grid[0] produces distinct x_groups and Hash keys.
    let mut wide_caps = poot_test_util::device_caps::vulkan_rdna3_igpu();
    wide_caps.max_grid[0] = u32::MAX;
    let narrow_caps = poot_test_util::device_caps::wgpu_rdna3_igpu();
    let spec_wide =
        DeltaChunkSpec::for_caps(DeltaChunkStage::ScaleBetaV, 48, 4096, 128, None, &wide_caps)
            .unwrap();
    let spec_narrow = DeltaChunkSpec::for_caps(
        DeltaChunkStage::ScaleBetaV,
        48,
        4096,
        128,
        None,
        &narrow_caps,
    )
    .unwrap();
    assert_ne!(spec_wide.x_groups, spec_narrow.x_groups);
    let hash_of = |s: &DeltaChunkSpec| {
        let mut hasher = DefaultHasher::new();
        s.hash(&mut hasher);
        hasher.finish()
    };
    assert_ne!(hash_of(&spec_wide), hash_of(&spec_narrow));
}

#[test]
fn delta_chunk_handles_steep_decay_and_padded_ut_solve_guard() {
    // Verify steep negative decay (g = -10.0, nonzero s_in) on padded L = 100 against reference.
    let fixture = ScanFixture::delta_rule(2, 100, 32, DELTA_CHUNK_SIZE);
    let mut inputs = fixture.inputs(29);
    // Drive log_a steeply negative in operand 3 (`g`).
    for (idx, g_val) in inputs.operands[3].iter_mut().enumerate() {
        *g_val = -10.0 - 0.1 * ((idx % 7) as f32);
    }
    let (want_y, want_s) = fixture.reference(&inputs);
    let c = DELTA_CHUNK_SIZE;
    let nc = fixture.len.div_ceil(c);
    let b = fixture.heads * nc;
    let caps = poot_test_util::device_caps::vulkan_rdna3_igpu();
    let mk = |stage, chunk_meta| {
        DeltaChunkSpec::for_caps(
            stage,
            fixture.heads,
            fixture.len,
            fixture.width,
            chunk_meta,
            &caps,
        )
        .unwrap()
    };
    let cumlog = run_delta_chunk(
        &mk(DeltaChunkStage::Cumlog, None),
        &[&inputs.operands[3]],
        b * c,
    );
    // Also verify UtSolve skips padded tail rows via `valid_i` even if padded KK entries are NaN.
    let mut kk = vec![0.0f32; b * c * c];
    for chunk_row in 36..c {
        for col in 0..chunk_row {
            kk[c * c + chunk_row * c + col] = f32::NAN;
        }
    }
    let t_mat = run_delta_chunk(
        &mk(
            DeltaChunkStage::UtSolve {
                mask: TriMask::Strict,
            },
            None,
        ),
        &[&kk, &cumlog, &inputs.operands[4]],
        b * c * c,
    );
    assert!(
        t_mat.iter().all(|v| v.is_finite()),
        "padded UtSolve rows must remain finite even when padded KK entries are NaN"
    );

    // Cross-check full steep-decay pipeline parity (run through ScanFixture inputs with steep g).
    let (y, s) = run_chunked_pipeline_interp_with_inputs(
        &fixture,
        &inputs,
        TriMask::Strict,
        TriMask::Inclusive,
    );
    assert_close(&y, &want_y, 2e-5);
    assert_close(&s, &want_s, 2e-5);
}
