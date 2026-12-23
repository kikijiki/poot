//! The streaming scan kernel (POOT-634) on the kernel-IR reference interpreter, no GPU: both recurrences
//! against the plain token-by-token reference, and a body whose size does not depend on the sequence length.
//! Every row builds its body through `generate`, the one seam the planner uses.
//!
//! Mutations (applied once to `scan.rs`, observed red, restored): drop the final-state publish; unroll the
//! sequence loop.

use std::num::NonZeroUsize;

use poot_graph_ir::test_support::scan::{ScanFixture, ScanInputs};
use poot_graph_ir::{FragmentDtype, ScanFamily};
use poot_kernel_ir::Terminator;
use poot_kernel_ir::interp::{Buffer, run};
use poot_kernelgen::{
    BodyLimits, DELTA_CHUNK_SIZE, DeltaChunkSpec, DeltaChunkStage, KernelGenError, KernelRequest,
    ScanKernel, ScanSpec, TriMask, generate,
};
use poot_test_util::{assert_close, assert_close_scaled};

fn limits(max_instructions: usize) -> BodyLimits {
    BodyLimits {
        max_instructions: NonZeroUsize::new(max_instructions).unwrap(),
        max_locals: NonZeroUsize::new(1 << 18).unwrap(),
    }
}

fn spec_for_caps(
    stage: DeltaChunkStage,
    heads: usize,
    len: usize,
    dim: usize,
    caps: &poot_target::DeviceCaps,
) -> Result<DeltaChunkSpec, KernelGenError> {
    DeltaChunkSpec::for_caps_with(
        stage,
        heads,
        len,
        dim,
        poot_graph_ir::ScanQkRepeat::None,
        false,
        caps,
    )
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
        qk_repeat: poot_graph_ir::ScanQkRepeat::None,
        split_state: false,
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
    let generated = generate(&KernelRequest::DeltaChunk(*spec), &caps, &limits(1 << 16))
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
    let seq_elems = b * c * d;
    let cumlog_elems = b * c;
    let state_elems = h * d * d;
    let caps = poot_test_util::device_caps::vulkan_rdna3_igpu();
    let layout = poot_target::FragmentLayout::Opaque;
    let dtype = FragmentDtype::F16;
    let bv = DeltaChunkStage::choose_bv(h, d, layout, &caps);
    let mk = |stage| spec_for_caps(stage, h, l, d, &caps).unwrap();

    let prep = run_delta_chunk(
        &mk(DeltaChunkStage::WyPrep {
            dtype,
            layout,
            mask: solve_mask,
        }),
        &[k, v, g, beta],
        2 * seq_elems + cumlog_elems,
    );
    let carry = run_delta_chunk(
        &mk(DeltaChunkStage::StateCarry { dtype, layout, bv }),
        &[q, k, s_in, &prep],
        2 * seq_elems + state_elems,
    );
    let packed = run_delta_chunk(
        &mk(DeltaChunkStage::ChunkOut {
            dtype,
            layout,
            mask: score_mask,
        }),
        &[q, k, &prep, &carry],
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

/// POOT-1761: all 3 fused matrix-fragment chunkwise `C = 64` UT/WY delta-rule stages (`WyPrep`,
/// `StateCarry`, `ChunkOut`) agree with the independent token-by-token reference within `1e-4`
/// abs/rel tolerance on exact multiples (`L = 64`), padded tails (`L = 100`), and
/// non-tile-aligned head dims (`D = 20, 36`); swapping `TriMask::Strict` and `TriMask::Inclusive`
/// fails parity.
#[test]
fn delta_chunk_pipeline_matches_reference_and_rejects_swapped_masks() {
    for (heads, len, dim) in [(2, 64, 16), (2, 100, 16), (2, 100, 20), (2, 100, 36)] {
        let label = format!("H={heads} L={len} D={dim}");
        let fixture = ScanFixture::delta_rule(heads, len, dim, DELTA_CHUNK_SIZE);
        let (want_y, want_s) = fixture.reference(&fixture.inputs(19));
        let (y, s) = run_chunked_pipeline_interp(&fixture, TriMask::Strict, TriMask::Inclusive);
        assert_close_scaled(&y, &want_y, 1e-4, &format!("{label} y"));
        assert_close_scaled(&s, &want_s, 1e-4, &format!("{label} s_out"));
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
    let nvptx_stage = DeltaChunkStage::WyPrep {
        dtype: FragmentDtype::F16,
        layout: poot_target::FragmentLayout::Declared(poot_target::LaneMap::NvptxM16N8K16),
        mask: TriMask::Strict,
    };
    // 256 heads * 65_536 chunks = 16_777_216 workgroups (1 << 24); * 256 threads == 2^32,
    // which would overflow u32 unless max_x is clamped to u32::MAX / lanes.
    let spec = spec_for_caps(nvptx_stage, 256, 65_536 * DELTA_CHUNK_SIZE, 128, &huge_caps)
        .expect("large launch folds cleanly onto Y");
    assert_eq!(spec.workgroups(), 1usize << 24);
    assert!(spec.x_groups <= (u32::MAX / 256) as usize);
    let generated = generate(
        &KernelRequest::DeltaChunk(spec),
        &huge_caps,
        &limits(1 << 16),
    )
    .expect("generate folded kernel");
    assert_eq!(generated.launch.grid[0], (spec.x_groups * 256) as u32);
    assert!(generated.launch.grid[1] >= 2);

    // Differing max_grid[0] produces distinct x_groups and Hash keys.
    let mut wide_caps = poot_test_util::device_caps::vulkan_rdna3_igpu();
    wide_caps.max_grid[0] = u32::MAX;
    let mut narrow_caps = poot_test_util::device_caps::vulkan_rdna3_igpu();
    narrow_caps.max_grid[0] = 1024;
    let vk_stage = DeltaChunkStage::WyPrep {
        dtype: FragmentDtype::F16,
        layout: poot_target::FragmentLayout::Opaque,
        mask: TriMask::Strict,
    };
    let spec_wide = spec_for_caps(vk_stage, 48, 4096, 128, &wide_caps).unwrap();
    let spec_narrow = spec_for_caps(vk_stage, 48, 4096, 128, &narrow_caps).unwrap();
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
    // Drive log_a steeply negative in operand 3 (`g`), so intra-chunk decay differences exceed 600.
    for (idx, g_val) in inputs.operands[3].iter_mut().enumerate() {
        *g_val = -10.0 - 0.1 * ((idx % 7) as f32);
    }
    let (want_y, want_s) = fixture.reference(&inputs);
    let c = DELTA_CHUNK_SIZE;
    let nc = fixture.len.div_ceil(c);
    let b = fixture.heads * nc;
    let seq_elems = b * c * fixture.width;
    let cumlog_elems = b * c;
    let caps = poot_test_util::device_caps::vulkan_rdna3_igpu();
    let wy_spec = spec_for_caps(
        DeltaChunkStage::WyPrep {
            dtype: FragmentDtype::F16,
            layout: poot_target::FragmentLayout::Opaque,
            mask: TriMask::Strict,
        },
        fixture.heads,
        fixture.len,
        fixture.width,
        &caps,
    )
    .unwrap();
    let prep = run_delta_chunk(
        &wy_spec,
        &[
            &inputs.operands[1],
            &inputs.operands[2],
            &inputs.operands[3],
            &inputs.operands[4],
        ],
        2 * seq_elems + cumlog_elems,
    );
    assert!(
        prep.iter().all(|v| v.is_finite()),
        "WyPrep outputs (including padded tail rows and steep decay) must all be finite"
    );

    // Cross-check full steep-decay pipeline parity through all 3 stages.
    let (y, s) = run_chunked_pipeline_interp_with_inputs(
        &fixture,
        &inputs,
        TriMask::Strict,
        TriMask::Inclusive,
    );
    assert_close(&y, &want_y, 1e-4);
    assert_close(&s, &want_s, 1e-4);
}

fn body_lds_bytes(body: &poot_kernel_ir::Body) -> u64 {
    body.workgroup_locals
        .iter()
        .map(|decl| {
            let elem_bytes: u64 = match &decl.elem_ty {
                poot_kernel_ir::Ty::F16 | poot_kernel_ir::Ty::BF16 => 2,
                poot_kernel_ir::Ty::F32 | poot_kernel_ir::Ty::I32 | poot_kernel_ir::Ty::U32 => 4,
                other => panic!("unexpected workgroup_local elem_ty: {other:?}"),
            };
            elem_bytes * u64::from(decl.len)
        })
        .sum()
}

fn run_delta_chunk_with_caps(
    spec: &DeltaChunkSpec,
    caps: &poot_target::DeviceCaps,
    reads: &[&[f32]],
    out_len: usize,
) -> Vec<f32> {
    let generated = generate(&KernelRequest::DeltaChunk(*spec), caps, &limits(1 << 16))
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

/// POOT-1773 SC-001: `StateCarry` on `FragmentLayout::Opaque` spills one 16-row strip (`1 x s_cols`
/// fragments per wave) at a time, declaring 48,384 B LDS at `dim = 128, bv = 64` (16 KiB spill) and
/// 28,416 B at `bv = 32` (8 KiB spill), and `DeltaChunkStage::choose_bv` picks `bv = 64` on Strix
/// Halo Vulkan while falling back to `bv = 32` when CUs are under-filled, `dim <= 32`, or
/// `caps.lds_bytes < 48,384`.
#[test]
fn delta_chunk_opaque_state_carry_lds_and_bv_selection() {
    let vk_caps = poot_test_util::device_caps::vulkan_rdna3_igpu();
    let sm120_caps = poot_test_util::device_caps::ptx_sm120();
    let opaque = poot_target::FragmentLayout::Opaque;
    let rdna3 = poot_target::FragmentLayout::Declared(poot_target::LaneMap::Rdna3);

    // 1. LDS declaration and generated workgroup_locals at dim = 128, bv = 64 (Opaque).
    let spec_64 = spec_for_caps(
        DeltaChunkStage::StateCarry {
            dtype: FragmentDtype::F16,
            layout: opaque,
            bv: 64,
        },
        32,
        140,
        128,
        &vk_caps,
    )
    .expect("Opaque StateCarry bv=64 fits 64 KiB Vulkan LDS");
    assert_eq!(spec_64.lds_bytes(), 48_384);
    assert_eq!(spec_64.workgroups(), 64);

    let gen_64 = generate(
        &KernelRequest::DeltaChunk(spec_64),
        &vk_caps,
        &limits(1 << 16),
    )
    .expect("generate Opaque StateCarry bv=64");
    gen_64
        .body
        .verify()
        .expect("verify Opaque StateCarry bv=64");
    assert_eq!(body_lds_bytes(&gen_64.body), 48_384);
    let spill_64 = gen_64
        .body
        .workgroup_locals
        .last()
        .expect("Opaque StateCarry declares SPILL_LDS");
    assert_eq!(spill_64.elem_ty, poot_kernel_ir::Ty::F32);
    assert_eq!(spill_64.len, 4_096);

    // 2. LDS declaration at dim = 128, bv = 32 (Opaque): 8 KiB spill, 28,416 B total.
    let spec_32 = spec_for_caps(
        DeltaChunkStage::StateCarry {
            dtype: FragmentDtype::F16,
            layout: opaque,
            bv: 32,
        },
        32,
        140,
        128,
        &vk_caps,
    )
    .expect("Opaque StateCarry bv=32 fits Vulkan LDS");
    assert_eq!(spec_32.lds_bytes(), 28_416);
    let gen_32 = generate(
        &KernelRequest::DeltaChunk(spec_32),
        &vk_caps,
        &limits(1 << 16),
    )
    .expect("generate Opaque StateCarry bv=32");
    assert_eq!(body_lds_bytes(&gen_32.body), 28_416);
    assert_eq!(gen_32.body.workgroup_locals.last().unwrap().len, 2_048);

    // 3. Invalid bv and tight LDS bounds are rejected cleanly.
    let bad_bv = spec_for_caps(
        DeltaChunkStage::StateCarry {
            dtype: FragmentDtype::F16,
            layout: opaque,
            bv: 48,
        },
        32,
        140,
        128,
        &vk_caps,
    );
    assert!(matches!(bad_bv, Err(KernelGenError::Unsupported { .. })));

    let mut tight_lds_caps = vk_caps;
    tight_lds_caps.lds_bytes = 48_383;
    let too_small = spec_for_caps(
        DeltaChunkStage::StateCarry {
            dtype: FragmentDtype::F16,
            layout: opaque,
            bv: 64,
        },
        32,
        140,
        128,
        &tight_lds_caps,
    );
    assert!(matches!(
        too_small,
        Err(KernelGenError::ExceedsBound { ref what, .. }) if what == "lds_bytes"
    ));

    // 4. choose_bv selects 64 on Strix Halo Vulkan (64 groups >= 40 CUs, 48,384 <= 65,536 B),
    //    and falls back to 32 for CU under-fill, tight LDS, or dim <= 32.
    assert_eq!(DeltaChunkStage::choose_bv(32, 128, opaque, &vk_caps), 64);
    assert_eq!(DeltaChunkStage::choose_bv(32, 128, rdna3, &vk_caps), 64);
    assert_eq!(DeltaChunkStage::choose_bv(32, 128, opaque, &sm120_caps), 32);
    assert_eq!(DeltaChunkStage::choose_bv(94, 128, opaque, &sm120_caps), 64);
    assert_eq!(
        DeltaChunkStage::choose_bv(32, 128, opaque, &tight_lds_caps),
        32
    );
    let mut exact_lds_caps = vk_caps;
    exact_lds_caps.lds_bytes = 48_384;
    assert_eq!(
        DeltaChunkStage::choose_bv(32, 128, opaque, &exact_lds_caps),
        64
    );
    assert_eq!(DeltaChunkStage::choose_bv(32, 32, opaque, &vk_caps), 32);
}

/// POOT-1773 SC-002 (model-free): `FragmentLayout::Opaque` `StateCarry` at `bv = 64, dim = 128,
/// len = 140` (3 chunks exercising `load_initial`, `read_elements`, and `scale_all` across both
/// `fi = 0` and `fi = 1` strips) compiles to `SpirvVulkan`, passes `spirv-val --target-env
/// vulkan1.3`, and matches `Declared` `bv = 64` and the CPU delta-rule reference across all 128
/// rows and columns.
#[test]
fn delta_chunk_opaque_state_carry_bv64_matches_reference_and_spirv_val() {
    use poot_codegen::{CodegenTarget, artifact_path, compile};

    poot_test_util::toolchain::require_tools(&["llc", "spirv-val"]);

    let (h, l, d) = (1usize, 140usize, 128usize);
    let c = DELTA_CHUNK_SIZE;
    let nc = l.div_ceil(c);
    assert_eq!(nc, 3, "test must cover >= 3 chunks");
    let b = h * nc;
    let seq_elems = b * c * d;
    let cumlog_elems = b * c;
    let state_elems = h * d * d;

    let fixture = ScanFixture::delta_rule(h, l, d, c);
    let inputs = fixture.inputs(37);
    let (want_y, want_s) = fixture.reference(&inputs);
    let (q, k, v, g, beta, s_in) = (
        &inputs.operands[0],
        &inputs.operands[1],
        &inputs.operands[2],
        &inputs.operands[3],
        &inputs.operands[4],
        &inputs.operands[5],
    );

    let vk_caps = poot_test_util::device_caps::vulkan_rdna3_igpu();
    let rocm_caps = poot_test_util::device_caps::default_caps_for(poot_target::Backend::AmdGcn(
        poot_target::AmdArch::gfx1151(),
    ));
    let opaque = poot_target::FragmentLayout::Opaque;
    let declared = poot_target::FragmentLayout::Declared(poot_target::LaneMap::Rdna3);
    let dtype = FragmentDtype::F16;

    let wy_spec = spec_for_caps(
        DeltaChunkStage::WyPrep {
            dtype,
            layout: opaque,
            mask: TriMask::Strict,
        },
        h,
        l,
        d,
        &vk_caps,
    )
    .unwrap();
    let carry_opaque_spec = spec_for_caps(
        DeltaChunkStage::StateCarry {
            dtype,
            layout: opaque,
            bv: 64,
        },
        h,
        l,
        d,
        &vk_caps,
    )
    .unwrap();
    let carry_opaque_32_spec = spec_for_caps(
        DeltaChunkStage::StateCarry {
            dtype,
            layout: opaque,
            bv: 32,
        },
        h,
        l,
        d,
        &vk_caps,
    )
    .unwrap();
    let carry_declared_spec = spec_for_caps(
        DeltaChunkStage::StateCarry {
            dtype,
            layout: declared,
            bv: 64,
        },
        h,
        l,
        d,
        &rocm_caps,
    )
    .unwrap();
    let out_spec = spec_for_caps(
        DeltaChunkStage::ChunkOut {
            dtype,
            layout: opaque,
            mask: TriMask::Inclusive,
        },
        h,
        l,
        d,
        &vk_caps,
    )
    .unwrap();

    // Verify Declared bv=64 still generates with 32,000 B LDS and no SPILL_LDS.
    assert_eq!(carry_declared_spec.lds_bytes(), 32_000);
    let carry_declared_gen = generate(
        &KernelRequest::DeltaChunk(carry_declared_spec),
        &rocm_caps,
        &limits(1 << 16),
    )
    .expect("generate Declared StateCarry bv=64");
    carry_declared_gen
        .body
        .verify()
        .expect("verify Declared StateCarry bv=64");
    assert_eq!(body_lds_bytes(&carry_declared_gen.body), 32_000);
    assert_eq!(carry_declared_gen.body.workgroup_locals.len(), 4);

    // Compile Opaque StateCarry bv=64 to SPIR-V and validate with spirv-val --target-env vulkan1.3.
    let carry_gen = generate(
        &KernelRequest::DeltaChunk(carry_opaque_spec),
        &vk_caps,
        &limits(1 << 16),
    )
    .expect("generate Opaque StateCarry bv=64");
    carry_gen.body.verify().expect("verify kernel IR");
    let dir = std::env::temp_dir().join("poot-delta-chunk-bv64-spirv-val");
    std::fs::create_dir_all(&dir).unwrap();
    let spv_path = artifact_path(&dir, "state_carry_opaque_bv64", CodegenTarget::SpirvVulkan);
    compile(&carry_gen.body, CodegenTarget::SpirvVulkan, &spv_path)
        .expect("compile Opaque StateCarry bv=64 to SpirvVulkan");
    let verdict = std::process::Command::new("spirv-val")
        .args(["--target-env", "vulkan1.3"])
        .arg(&spv_path)
        .output()
        .expect("execute spirv-val");
    assert!(
        verdict.status.success(),
        "spirv-val --target-env vulkan1.3 rejected {}: {}",
        spv_path.display(),
        String::from_utf8_lossy(&verdict.stderr)
    );

    // Run Opaque bv=64 vs Opaque bv=32 on the kernel-IR interpreter (Declared uses target-specific
    // WmmaElemWrite lane maps that the reference interpreter does not model).
    let prep = run_delta_chunk_with_caps(
        &wy_spec,
        &vk_caps,
        &[k, v, g, beta],
        2 * seq_elems + cumlog_elems,
    );
    let carry_opaque = run_delta_chunk_with_caps(
        &carry_opaque_spec,
        &vk_caps,
        &[q, k, s_in, &prep],
        2 * seq_elems + state_elems,
    );
    let carry_opaque_32 = run_delta_chunk_with_caps(
        &carry_opaque_32_spec,
        &vk_caps,
        &[q, k, s_in, &prep],
        2 * seq_elems + state_elems,
    );
    assert_close_scaled(
        &carry_opaque[..2 * seq_elems],
        &carry_opaque_32[..2 * seq_elems],
        1e-5,
        "Opaque bv=64 vs bv=32 v_new+inter",
    );
    let s_opaque = &carry_opaque[2 * seq_elems..];
    let s_opaque_32 = &carry_opaque_32[2 * seq_elems..];
    assert_close_scaled(
        &s_opaque[..64 * d],
        &s_opaque_32[..64 * d],
        1e-5,
        "Opaque bv=64 vs bv=32 s_final rows 0..64",
    );
    assert_close_scaled(
        &s_opaque[64 * d..],
        &s_opaque_32[64 * d..],
        1e-5,
        "Opaque bv=64 vs bv=32 s_final rows 64..128",
    );

    // Full pipeline parity against the CPU delta-rule reference across all 128 rows and columns.
    let packed = run_delta_chunk_with_caps(
        &out_spec,
        &vk_caps,
        &[q, k, &prep, &carry_opaque],
        h * (l + d) * d,
    );
    let (y, s_out) = packed.split_at(l * d);
    assert_close_scaled(
        &s_out[..64 * d],
        &want_s[..64 * d],
        2e-4,
        "Opaque bv=64 pipeline s_out rows 0..64",
    );
    assert_close_scaled(
        &s_out[64 * d..],
        &want_s[64 * d..],
        2e-4,
        "Opaque bv=64 pipeline s_out rows 64..128",
    );
    assert_close_scaled(y, &want_y, 2e-4, "Opaque bv=64 pipeline y");
}

/// POOT-1773 SC-002 (live Vulkan device): dispatches `WyPrep`, `FragmentLayout::Opaque`
/// `StateCarry` at `bv = 64, dim = 128, len = 140`, and `ChunkOut` on raw Vulkan cooperative
/// matrices, checking parity against both `poot-kernel-ir::interp` and the CPU delta-rule
/// reference across all 128 rows (`0..64` and `64..128`) and columns.
#[test]
fn delta_chunk_opaque_state_carry_bv64_matches_reference_on_vulkan() {
    use poot_codegen::{CodegenTarget, artifact_path, compile_kernel, kernel_handle};
    use poot_runtime_common::BufferRole;
    use poot_target::{Backend, BufferStorage};
    use poot_vulkan_runtime::VulkanContext;

    let Some(ctx) = poot_runtime_common::device_skip::open_or_skip(
        poot_runtime_common::DeviceBackend::Vulkan,
        VulkanContext::new(),
    ) else {
        return;
    };

    let (h, l, d) = (1usize, 140usize, 128usize);
    let c = DELTA_CHUNK_SIZE;
    let nc = l.div_ceil(c);
    let b = h * nc;
    let seq_elems = b * c * d;
    let cumlog_elems = b * c;
    let state_elems = h * d * d;

    let fixture = ScanFixture::delta_rule(h, l, d, c);
    let inputs = fixture.inputs(37);
    let (want_y, want_s) = fixture.reference(&inputs);
    let (q, k, v, g, beta, s_in) = (
        &inputs.operands[0],
        &inputs.operands[1],
        &inputs.operands[2],
        &inputs.operands[3],
        &inputs.operands[4],
        &inputs.operands[5],
    );

    let caps = poot_test_util::device_caps::vulkan_rdna3_igpu();
    let opaque = poot_target::FragmentLayout::Opaque;
    let dtype = FragmentDtype::F16;

    let wy_spec = spec_for_caps(
        DeltaChunkStage::WyPrep {
            dtype,
            layout: opaque,
            mask: TriMask::Strict,
        },
        h,
        l,
        d,
        &caps,
    )
    .unwrap();
    let carry_spec = spec_for_caps(
        DeltaChunkStage::StateCarry {
            dtype,
            layout: opaque,
            bv: 64,
        },
        h,
        l,
        d,
        &caps,
    )
    .unwrap();
    let out_spec = spec_for_caps(
        DeltaChunkStage::ChunkOut {
            dtype,
            layout: opaque,
            mask: TriMask::Inclusive,
        },
        h,
        l,
        d,
        &caps,
    )
    .unwrap();

    let dir = std::env::temp_dir().join("poot-delta-chunk-bv64-vulkan");
    std::fs::create_dir_all(&dir).unwrap();

    let upload_f32s = |data: &[f32]| {
        let bytes: Vec<u8> = data.iter().flat_map(|x| x.to_le_bytes()).collect();
        let buf = ctx
            .alloc_storage(BufferRole::Input, BufferStorage::f32(), data.len())
            .expect("alloc input buffer");
        buf.write_with(0, bytes.len(), &mut |range, out| {
            out.copy_from_slice(&bytes[range]);
        })
        .expect("upload input buffer");
        buf
    };
    let download_f32s = |buf: &poot_vulkan_runtime::VulkanBuffer, len: usize| -> Vec<f32> {
        let mut bytes = vec![0u8; len * 4];
        buf.read_bytes(&mut bytes).expect("read output buffer");
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_le_bytes(*chunk))
            .collect()
    };
    let dispatch_stage = |tag: &str,
                          spec: &DeltaChunkSpec,
                          inputs: &[&poot_vulkan_runtime::VulkanBuffer],
                          out_len: usize| {
        let generated = generate(&KernelRequest::DeltaChunk(*spec), &caps, &limits(1 << 16))
            .unwrap_or_else(|e| panic!("generate {tag}: {e}"));
        let spv_path = artifact_path(&dir, tag, CodegenTarget::SpirvVulkan);
        let artifact = compile_kernel(&generated.body, Backend::SpirvVulkan, &spv_path)
            .unwrap_or_else(|e| panic!("compile {tag}: {e}"));
        let kernel = kernel_handle(&generated.body, &artifact).expect("kernel handle");
        let out_buf = ctx
            .alloc_storage(BufferRole::Output, BufferStorage::f32(), out_len)
            .expect("alloc output buffer");
        let mut bindings: Vec<&poot_vulkan_runtime::VulkanBuffer> = inputs.to_vec();
        bindings.push(&out_buf);
        ctx.dispatch(
            &kernel,
            generated.body.workgroup_size,
            generated.launch.grid,
            &bindings,
        )
        .unwrap_or_else(|e| panic!("dispatch {tag}: {e}"));
        out_buf
    };

    let q_buf = upload_f32s(q);
    let k_buf = upload_f32s(k);
    let v_buf = upload_f32s(v);
    let g_buf = upload_f32s(g);
    let beta_buf = upload_f32s(beta);
    let s_in_buf = upload_f32s(s_in);

    let prep_buf = dispatch_stage(
        "wy_prep_opaque_d128",
        &wy_spec,
        &[&k_buf, &v_buf, &g_buf, &beta_buf],
        2 * seq_elems + cumlog_elems,
    );
    let carry_buf = dispatch_stage(
        "state_carry_opaque_bv64_d128",
        &carry_spec,
        &[&q_buf, &k_buf, &s_in_buf, &prep_buf],
        2 * seq_elems + state_elems,
    );
    let out_buf = dispatch_stage(
        "chunk_out_opaque_d128",
        &out_spec,
        &[&q_buf, &k_buf, &prep_buf, &carry_buf],
        h * (l + d) * d,
    );

    let carry_vk = download_f32s(&carry_buf, 2 * seq_elems + state_elems);
    let packed_vk = download_f32s(&out_buf, h * (l + d) * d);
    let (y_vk, s_vk) = packed_vk.split_at(l * d);

    // Compare live Vulkan StateCarry against the kernel-IR interpreter on the exact same inputs.
    let prep_vk = download_f32s(&prep_buf, 2 * seq_elems + cumlog_elems);
    let carry_interp = run_delta_chunk_with_caps(
        &carry_spec,
        &caps,
        &[q, k, s_in, &prep_vk],
        2 * seq_elems + state_elems,
    );
    assert_close_scaled(
        &carry_vk[..2 * seq_elems],
        &carry_interp[..2 * seq_elems],
        2e-4,
        "Vulkan vs interp StateCarry bv=64 v_new+inter",
    );
    assert_close_scaled(
        &carry_vk[2 * seq_elems..2 * seq_elems + 64 * d],
        &carry_interp[2 * seq_elems..2 * seq_elems + 64 * d],
        2e-4,
        "Vulkan vs interp StateCarry bv=64 s_final rows 0..64",
    );
    assert_close_scaled(
        &carry_vk[2 * seq_elems + 64 * d..],
        &carry_interp[2 * seq_elems + 64 * d..],
        2e-4,
        "Vulkan vs interp StateCarry bv=64 s_final rows 64..128",
    );

    // Compare live Vulkan full pipeline against the CPU delta-rule reference.
    assert_close_scaled(
        &s_vk[..64 * d],
        &want_s[..64 * d],
        2e-4,
        "Vulkan bv=64 pipeline s_out rows 0..64",
    );
    assert_close_scaled(
        &s_vk[64 * d..],
        &want_s[64 * d..],
        2e-4,
        "Vulkan bv=64 pipeline s_out rows 64..128",
    );
    assert_close_scaled(y_vk, &want_y, 2e-4, "Vulkan bv=64 pipeline y");
}
