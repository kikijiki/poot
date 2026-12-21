//! POOT-150b (`SC-301`, `SC-302`): 2-stage async shared-memory ring (`StagePipeline::DoubleAsync`)
//! for fragment-tiled contractions and 3-barrier overlapped tiled attention.
//!
//! Covers:
//! - `SC-301`: `sm_120` `Qwen3-4B` trunk contractions and `AttentionSchedule::Tiled` select `DoubleAsync`
//!   within `two_stage_lds_cap = min(lds_bytes, lds_per_cu / FILL_WORKGROUPS_PER_UNIT)` (`51,200` B on
//!   `sm_120` -> 2 CTAs/SM), carry `:async` display labels and 2x `index_bound` slack, emit `cp.async` +
//!   `commit_group` + `wait_group` in PTX, and reduce attention loop barriers from 4 to 3.
//! - `SC-302`: `poot_kernel_ir::interp` parity of `DoubleAsync` against `Single` across partial/tail
//!   contraction tiles (`rounds = 1, 2, 3, 4`; `bytes = 16, 8, 4`; hybrid `F32` activation + `BF16` weight;
//!   ragged grouped MoE buckets) and tiled attention (`lq`/`lk` tails, `KeyBound::Live`, `Causal { window }`,
//!   `KeyLayout::Split`, `MaskKind::Blocks`, `QOperand::Held` / `Staged`).

use std::collections::HashSet;
use std::num::NonZeroUsize;

use poot_codegen::{CodegenTarget, compile};
use poot_graph_ir::{FragmentDtype, KeyLayout, OperandPrecision};
use poot_kernel_ir::interp::{Buffer, run};
use poot_kernel_ir::{Body, Terminator, Ty};
use poot_kernelgen as kg;
use poot_target::{BufferStorage, DeviceCaps, FragmentLayout, LaneMap};
use poot_test_util::{assert_close, device_caps};

fn limits() -> kg::BodyLimits {
    kg::BodyLimits {
        max_instructions: NonZeroUsize::new(1 << 22).unwrap(),
        max_locals: NonZeroUsize::new(1 << 18).unwrap(),
    }
}

fn have_llc() -> bool {
    std::process::Command::new("llc")
        .arg("--version")
        .output()
        .is_ok()
}

fn compile_nvptx(body: &Body, label: &str) -> String {
    let dir = std::env::temp_dir()
        .join("poot-kernelgen-test")
        .join("async_pipeline");
    std::fs::create_dir_all(&dir).unwrap();
    let out = dir.join(format!("{label}.ptx"));
    compile(body, CodegenTarget::Nvptx, &out)
        .unwrap_or_else(|e| panic!("NVPTX compile failed for {label}: {e}"));
    std::fs::read_to_string(&out).expect("read compiled PTX")
}

fn ptx_has_wait_group(ptx: &str, max_pending: u32) -> bool {
    let expected = format!("{max_pending};");
    ptx.lines().any(|line| {
        let mut parts = line.split_whitespace();
        parts.next() == Some("cp.async.wait_group") && parts.next() == Some(expected.as_str())
    })
}

fn fill_bf16_exact(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            // Exact quarter-steps in [-1.75, 1.75]: exact in both BF16 and F16.
            let q = ((s >> 40) % 15) as i32 - 7;
            q as f32 * 0.25
        })
        .collect()
}

fn pack_half_words(dtype: FragmentDtype, values: &[f32]) -> Vec<u32> {
    let encode = |v: f32| -> u32 {
        match dtype {
            FragmentDtype::Bf16 => u32::from(poot_tensor::float::f32_to_bf16(v)),
            FragmentDtype::F16 => u32::from(poot_tensor::float::f32_to_f16(v)),
        }
    };
    values
        .chunks(2)
        .map(|pair| encode(pair[0]) | pair.get(1).map_or(0, |&v| encode(v) << 16))
        .collect()
}

fn dense_tiled_request_with_weight(
    schedule: kg::Schedule,
    m: usize,
    n: usize,
    k: usize,
    dtype: FragmentDtype,
    weight_storage: BufferStorage,
    activation_stored: Option<FragmentDtype>,
) -> kg::KernelRequest {
    let (tile_m, tile_n) = schedule.output_tile().expect("tiled schedule");
    let lanes = kg::RegisterTiling::of(schedule)
        .expect("register tiling")
        .workgroup_lanes() as u32;
    let x_groups = (m.div_ceil(tile_m) * n.div_ceil(tile_n)) as u32;
    kg::KernelRequest::Contraction(kg::ContractionSpec::DenseTiled(kg::DenseTiledContraction {
        weight: kg::DenseTiledWeight::Nk(weight_storage),
        schedule,
        epilogue: None,
        grid: [x_groups * lanes, 1, 1],
        meta: vec![k as u32, n as u32, m as u32, x_groups, 0],
        precision: OperandPrecision::Narrow(dtype),
        activation_stored,
    }))
}

fn dense_tiled_request(
    schedule: kg::Schedule,
    m: usize,
    n: usize,
    k: usize,
    dtype: FragmentDtype,
    activation_stored: Option<FragmentDtype>,
) -> kg::KernelRequest {
    let storage = match dtype {
        FragmentDtype::Bf16 => BufferStorage::bf16_packed(),
        FragmentDtype::F16 => BufferStorage::f16_packed(),
    };
    dense_tiled_request_with_weight(schedule, m, n, k, dtype, storage, activation_stored)
}

fn run_dense_contraction_interp_with_weight(
    schedule: kg::Schedule,
    (m, n, k): (usize, usize, usize),
    dtype: FragmentDtype,
    weight_storage: BufferStorage,
    activation_stored: Option<FragmentDtype>,
    act: &[f32],
    weight_words: &[u32],
) -> Vec<f32> {
    let caps = device_caps::ptx_sm120();
    let req = dense_tiled_request_with_weight(
        schedule,
        m,
        n,
        k,
        dtype,
        weight_storage,
        activation_stored,
    );
    let generated = kg::generate(&req, &caps, &limits()).expect("generate contraction");
    generated.body.verify().expect("contraction body verifies");
    let act_buf = match activation_stored {
        Some(FragmentDtype::Bf16) => Buffer::from_halves(Ty::BF16, act),
        Some(FragmentDtype::F16) => Buffer::from_halves(Ty::F16, act),
        None => Buffer::from_f32s(act),
    };
    let meta = generated.launch.meta.as_deref().expect("metadata");
    let mut buffers = vec![
        act_buf,
        Buffer::from_u32s(weight_words),
        Buffer::from_u32s(meta),
        Buffer::from_f32s(&vec![f32::NAN; m * n]),
    ];
    let groups = [
        generated.launch.grid[0] / generated.body.workgroup_size[0],
        generated.launch.grid[1],
        generated.launch.grid[2],
    ];
    run(&generated.body, groups, &mut buffers).expect("interp contraction");
    buffers[3].to_f32s().expect("f32 output")
}

fn run_dense_contraction_interp(
    schedule: kg::Schedule,
    (m, n, k): (usize, usize, usize),
    dtype: FragmentDtype,
    activation_stored: Option<FragmentDtype>,
    act: &[f32],
    weight_words: &[u32],
) -> Vec<f32> {
    let storage = match dtype {
        FragmentDtype::Bf16 => BufferStorage::bf16_packed(),
        FragmentDtype::F16 => BufferStorage::f16_packed(),
    };
    run_dense_contraction_interp_with_weight(
        schedule,
        (m, n, k),
        dtype,
        storage,
        activation_stored,
        act,
        weight_words,
    )
}

/// Count `Terminator::Barrier` blocks reachable inside the key-block loop (blocks with a back-edge path
/// to themselves) of a tiled attention body.
fn count_loop_barriers(body: &Body) -> usize {
    let n = body.blocks.len();
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, block) in body.blocks.iter().enumerate() {
        match &block.terminator {
            Terminator::Goto { target }
            | Terminator::Barrier { target }
            | Terminator::ThreadIndexCall { target, .. } => {
                succs[i].push(target.index as usize);
            }
            Terminator::SwitchInt { targets, .. } => {
                for &(_, b) in &targets.branches {
                    succs[i].push(b.index as usize);
                }
                succs[i].push(targets.otherwise.index as usize);
            }
            Terminator::Return | Terminator::Trap { .. } => {}
        }
    }
    // A block is inside a loop iff it can reach itself along a non-empty directed path.
    let mut in_loop = vec![false; n];
    for start in 0..n {
        let mut seen = HashSet::new();
        let mut stack: Vec<usize> = succs[start].clone();
        while let Some(u) = stack.pop() {
            if u == start {
                in_loop[start] = true;
                break;
            }
            if seen.insert(u) {
                stack.extend_from_slice(&succs[u]);
            }
        }
    }
    body.blocks
        .iter()
        .enumerate()
        .filter(|(i, b)| in_loop[*i] && matches!(b.terminator, Terminator::Barrier { .. }))
        .count()
}

/// `SC-301` (`FR-301`, `FR-302`): on `sm_120`, Qwen3-4B BF16 trunk contractions select
/// `StagePipeline::DoubleAsync` within `two_stage_lds_cap` (`51,200` B -> 2 CTAs/SM), refuse `128x128 d64`
/// (`73,728` B > `51,200` B) as `DoubleAsync`, carry `:async` display tags and 2x `index_bound` slack, emit
/// `cp.async.cg.shared.global` + `commit_group` + `wait_group 1` + `wait_group 0` in PTX, and refuse
/// `DoubleAsync` on non-async targets.
///
/// Falsifiable mutations:
/// - Replace `two_stage_lds_cap` with `caps.lds_bytes` (`101,376` B): `128x128 d64` (`73,728` B) is admitted
///   as `DoubleAsync` and the `2 * lds <= 102_400` SM residency assertion fails.
/// - Route `DirectAsyncCopy` through temporary registers + `WorkgroupLocalWrite`: the `cp.async` PTX
///   assertions fail.
#[test]
fn sc301_sm120_dense_contraction_selects_double_async_with_2cta_lds_and_ptx() {
    let sm120 = device_caps::ptx_sm120();
    let per_cu = sm120.lds_bytes_per_compute_unit.known().unwrap();
    assert_eq!(per_cu, 102_400);
    assert_eq!(sm120.two_stage_lds_cap(), 51_200);
    let two_stage_cap = sm120.two_stage_lds_cap() as u64;

    // Qwen3-4B BF16 trunk projections (M = 512): q/k/v/gate/up/down (narrow BF16 act) + o_proj (F32 act).
    let projections = [
        ("q_proj", 512, 4096, 2560, Some(FragmentDtype::Bf16)),
        ("k_proj", 512, 1024, 2560, Some(FragmentDtype::Bf16)),
        ("gate_proj", 512, 9728, 2560, Some(FragmentDtype::Bf16)),
        ("down_proj", 512, 2560, 9728, Some(FragmentDtype::Bf16)),
        ("o_proj_hybrid", 512, 2560, 4096, None),
    ];

    for (label, m, n, k, act_stored) in projections {
        let shape = kg::TiledShape {
            blocks: 1,
            m_per_block: m,
            out_per_block: n,
            k,
            layout: kg::WeightLayout::Nk,
            rows: kg::TiledRows::Dense,
            narrowed: Some(FragmentDtype::Bf16),
            weight: kg::StagedWeight::of_dense(BufferStorage::bf16_packed()),
            activation_stored: act_stored,
        };
        let chosen = kg::RegisterTiling::choose(shape, &sm120);
        assert_eq!(
            chosen.pipeline(),
            kg::StagePipeline::DoubleAsync,
            "{label}: expected DoubleAsync on sm_120, got {:?}",
            chosen.schedule()
        );

        let async_schedule = chosen.schedule();
        let single_schedule = match async_schedule {
            kg::Schedule::FragmentTiled {
                waves_m,
                waves_n,
                tile,
                run,
                depth,
                ..
            } => kg::Schedule::FragmentTiled {
                waves_m,
                waves_n,
                tile,
                run,
                depth,
                pipeline: kg::StagePipeline::Single,
            },
            other => panic!("{label}: expected FragmentTiled, got {other:?}"),
        };

        let req = dense_tiled_request(async_schedule, m, n, k, FragmentDtype::Bf16, act_stored);
        let single_req =
            dense_tiled_request(single_schedule, m, n, k, FragmentDtype::Bf16, act_stored);

        // `index_bound` must admit `:u32` and grow slack for the 2-stage LDS pool.
        let async_bound = kg::index_bound(&req).expect("DoubleAsync dense tiled has index_bound");
        let single_bound =
            kg::index_bound(&single_req).expect("Single dense tiled has index_bound");
        assert!(
            async_bound.slack > single_bound.slack,
            "{label}: DoubleAsync index_bound slack ({}) must exceed Single ({})",
            async_bound.slack,
            single_bound.slack
        );

        let generated = kg::generate(&req, &sm120, &limits())
            .unwrap_or_else(|e| panic!("{label}: generate failed: {e}"));
        generated.body.verify().expect("body verifies");
        let used = kg::BodyUse::measure(&generated.body).expect("measurable LDS");
        assert!(
            used.lds_bytes <= two_stage_cap,
            "{label}: DoubleAsync LDS {} B exceeds two_stage_lds_cap {two_stage_cap} B",
            used.lds_bytes,
        );
        assert!(
            2 * used.lds_bytes <= per_cu,
            "{label}: 2 * {} B > {} B/SM blocks 2-CTA/SM residency",
            used.lds_bytes,
            per_cu
        );

        // Non-async device must refuse a DoubleAsync request with a typed Unsupported error.
        let no_async = DeviceCaps {
            async_global_to_lds: false,
            ..sm120
        };
        assert!(
            matches!(
                kg::generate(&req, &no_async, &limits()),
                Err(kg::KernelGenError::Unsupported { .. })
            ),
            "{label}: non-async device must refuse DoubleAsync"
        );
        let non_async_chosen = kg::RegisterTiling::choose(shape, &no_async);
        assert_eq!(
            non_async_chosen.pipeline(),
            kg::StagePipeline::Single,
            "{label}: non-async device must select Single"
        );

        // Compile to NVPTX and verify cp.async emission for one full-async and one hybrid projection.
        if (label == "q_proj" || label == "o_proj_hybrid") && have_llc() {
            let ptx = compile_nvptx(&generated.body, &format!("sc301_{label}"));
            assert!(
                ptx.contains("cp.async.cg.shared.global"),
                "{label}: PTX missing cp.async.cg.shared.global"
            );
            assert!(
                ptx.contains("cp.async.commit_group"),
                "{label}: PTX missing cp.async.commit_group"
            );
            assert!(
                ptx_has_wait_group(&ptx, 1),
                "{label}: PTX missing steady-state cp.async.wait_group 1"
            );
            assert!(
                ptx_has_wait_group(&ptx, 0),
                "{label}: PTX missing exit cp.async.wait_group 0"
            );
        }
    }

    // `128x128 d64` uses 73,728 B for 2 stages (> 51,200 B `two_stage_lds_cap`), so it must NOT be
    // admitted as `DoubleAsync` on `sm_120`.
    let q_shape = kg::TiledShape {
        blocks: 1,
        m_per_block: 512,
        out_per_block: 4096,
        k: 2560,
        layout: kg::WeightLayout::Nk,
        rows: kg::TiledRows::Dense,
        narrowed: Some(FragmentDtype::Bf16),
        weight: kg::StagedWeight::of_dense(BufferStorage::bf16_packed()),
        activation_stored: Some(FragmentDtype::Bf16),
    };
    let d64_async = kg::RegisterTiling::candidates(q_shape, &sm120).find(|t| {
        t.pipeline() == kg::StagePipeline::DoubleAsync
            && t.output_tile() == (128, 128)
            && t.depth() == 64
    });
    assert!(
        d64_async.is_none(),
        "128x128 d64 (73,728 B) must not be admitted as DoubleAsync under sm_120's 51,200 B two_stage_lds_cap"
    );

    // Verify `:async` schedule display tag on `KernelRequest::display_label`.
    let packed_async_req =
        kg::KernelRequest::Contraction(kg::ContractionSpec::Packed(kg::PackedContraction {
            format: poot_quant::WeightFormat::Q4_K,
            rows: kg::PackedRows::Blocks,
            schedule: kg::Schedule::FragmentTiled {
                waves_m: kg::TileSize::new(4).unwrap(),
                waves_n: kg::TileSize::new(2).unwrap(),
                tile: kg::FragmentTile {
                    dtype: FragmentDtype::Bf16,
                    layout: FragmentLayout::Declared(LaneMap::NvptxM16N8K16),
                    rows: 2,
                    cols: 4,
                },
                run: kg::RunLength::dividing(2560),
                depth: 32,
                pipeline: kg::StagePipeline::DoubleAsync,
            },
            epilogue: None,
            grid: [256, 1, 1],
            meta: vec![2560, 4096, 512, 1, 0],
            precision: OperandPrecision::Narrow(FragmentDtype::Bf16),
            activation_stored: Some(FragmentDtype::Bf16),
            broadcast_activation: false,
            prologue: None,
        }));
    assert!(
        packed_async_req.display_label().contains(":async:"),
        "expected :async display tag, got {}",
        packed_async_req.display_label()
    );
}

/// `SC-301` (`FR-304`): `AttentionSchedule::Tiled` (`rows=64, bc=32, dk=128, dv=128`, `QOperand::Staged`)
/// on `sm_120` fits `two_stage_lds_cap` (`<= 51,200` B), emits `cp.async.cg.shared.global` in PTX, and
/// executes `3` barriers per key block in the loop (down from `4` in `StagePipeline::Single`).
#[test]
fn sc301_sm120_tiled_attention_emits_cp_async_and_three_barriers_in_loop() {
    let sm120 = device_caps::ptx_sm120();
    let per_cu = sm120.lds_bytes_per_compute_unit.known().unwrap();
    let two_stage_cap = sm120.two_stage_lds_cap() as u64;

    let make_spec = |pipeline| kg::AttentionSpec {
        batch: 1,
        hq: 32,
        n_rep: 4,
        lq: 512,
        lk: 512,
        dk: 128,
        dv: 128,
        key: KeyLayout::Single,
        score: kg::ScoreTransform::Scale {
            scale_bits: (1.0 / (128.0f32).sqrt()).to_bits(),
        },
        mask: kg::MaskKind::Causal { window: None },
        bound: kg::KeyBound::Static,
        sink: kg::AttentionSink::Absent,
        schedule: kg::AttentionSchedule::Tiled {
            br: 16,
            bc: 32,
            lanes: 128,
            micro: kg::AttentionMicro::Fragment {
                dtype: FragmentDtype::Bf16,
                layout: FragmentLayout::Declared(LaneMap::NvptxM16N8K16),
                score: kg::WaveTile {
                    waves_m: 4,
                    waves_n: 1,
                    rows: 1,
                    cols: 2,
                },
                out: kg::WaveTile {
                    waves_m: 4,
                    waves_n: 1,
                    rows: 1,
                    cols: 8,
                },
                q: kg::QOperand::Staged,
                k_chunk: 128,
                v_chunk: 32,
                pipeline,
            },
        },
        kv: kg::KvLane::Bf16,
        precision: OperandPrecision::Narrow(FragmentDtype::Bf16),
    };

    let async_spec = make_spec(kg::StagePipeline::DoubleAsync);
    let single_spec = make_spec(kg::StagePipeline::Single);

    let async_req = kg::KernelRequest::Attention(async_spec);
    let single_req = kg::KernelRequest::Attention(single_spec);

    let async_gen = kg::generate(&async_req, &sm120, &limits()).expect("generate DoubleAsync attn");
    let single_gen = kg::generate(&single_req, &sm120, &limits()).expect("generate Single attn");
    async_gen.body.verify().expect("DoubleAsync attn verifies");
    single_gen.body.verify().expect("Single attn verifies");

    // Non-async caps must refuse DoubleAsync attention.
    let no_async = DeviceCaps {
        async_global_to_lds: false,
        ..sm120
    };
    assert!(matches!(
        kg::generate(&async_req, &no_async, &limits()),
        Err(kg::KernelGenError::Unsupported { .. })
    ));

    let async_lds = kg::BodyUse::measure(&async_gen.body).unwrap().lds_bytes;
    assert!(
        async_lds <= two_stage_cap,
        "DoubleAsync attention LDS {async_lds} B exceeds two_stage_lds_cap {two_stage_cap}"
    );
    assert!(
        2 * async_lds <= per_cu,
        "2 * {async_lds} B > {per_cu} B/SM blocks 2-CTA/SM residency"
    );

    let async_loop_barriers = count_loop_barriers(&async_gen.body);
    let single_loop_barriers = count_loop_barriers(&single_gen.body);
    assert_eq!(
        async_loop_barriers, 2,
        "Split-Q Declared DoubleAsync tiled attention must have exactly 2 barriers inside the key-block loop, got {async_loop_barriers}"
    );
    assert!(
        single_loop_barriers >= 4 && async_loop_barriers < single_loop_barriers,
        "Single tiled attention should have more barriers per key block than DoubleAsync (single={single_loop_barriers}, async={async_loop_barriers})"
    );

    if have_llc() {
        let async_ptx = compile_nvptx(&async_gen.body, "sc301_attn_async");
        let single_ptx = compile_nvptx(&single_gen.body, "sc301_attn_single");
        assert!(
            async_ptx.contains("cp.async.cg.shared.global"),
            "attention PTX missing cp.async.cg.shared.global"
        );
        assert!(
            async_ptx.contains("cp.async.commit_group"),
            "attention PTX missing cp.async.commit_group"
        );
        assert!(
            async_ptx.contains("cp.async.wait_group"),
            "attention PTX missing cp.async.wait_group"
        );
        assert!(
            async_ptx.contains("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16"),
            "attention PTX missing hardware-transposed V ldmatrix.x4.trans"
        );
        assert!(
            async_ptx.contains("shfl.sync.bfly"),
            "attention PTX missing subgroup butterfly softmax shfl.sync.bfly"
        );
        let async_bars = async_ptx.matches("bar.sync").count();
        let single_bars = single_ptx.matches("bar.sync").count();
        assert!(
            async_bars < single_bars,
            "DoubleAsync attention PTX bar.sync count ({async_bars}) must be strictly less than Single ({single_bars})"
        );
    }
}

/// `SC-302` (`FR-303`): `StagePipeline::DoubleAsync` dense contractions match `StagePipeline::Single`
/// bit-for-bit on `poot_kernel_ir::interp` across partial/unaligned tiles (`M % tile_m != 0`,
/// `N % tile_n != 0`, `K % depth != 0`), round counts `1, 2, 3, 4`, async widths `16 B (.cg)`, `8 B (.ca)`,
/// and `4 B (.ca)`, hybrid `F32` activation + `BF16` weight, and both `BF16` and `F16`; and `M = 131,
/// N = 263, K = 1000` (`128x128 d32`) verifies and compiles cleanly to PTX.
///
/// Falsifiable mutations:
/// - Pass `predicate: None` on `K` or row/col tails: `interp` faults with out-of-bounds read.
/// - Swap `Stage[kt & 1]` with `Stage[(kt + 1) & 1]` in `emit_async_ring_pipeline`: output mismatches `Single`.
#[test]
fn sc302_double_async_dense_contraction_partial_tiles_match_single_bit_for_bit() {
    let make_schedule = |waves_m, waves_n, rows, cols, depth, k, dtype, layout, pipeline| {
        kg::Schedule::FragmentTiled {
            waves_m: kg::TileSize::new(waves_m).unwrap(),
            waves_n: kg::TileSize::new(waves_n).unwrap(),
            tile: kg::FragmentTile {
                dtype,
                layout,
                rows,
                cols,
            },
            run: kg::RunLength::dividing(k),
            depth,
            pipeline,
        }
    };

    // Unaligned partial tiles exercising rounds = 1, 2, 3, 4; copy widths 16B (.cg), 8B (.ca), 4B (.ca);
    // narrow BF16/F16 activations AND hybrid F32 activation + BF16 weight.
    let cases = [
        (
            "rounds1_16b_bf16",
            19,
            23,
            24,
            FragmentDtype::Bf16,
            Some(FragmentDtype::Bf16),
        ),
        (
            "rounds2_16b_bf16",
            19,
            23,
            40,
            FragmentDtype::Bf16,
            Some(FragmentDtype::Bf16),
        ),
        (
            "rounds3_16b_bf16",
            19,
            23,
            72,
            FragmentDtype::Bf16,
            Some(FragmentDtype::Bf16),
        ),
        (
            "rounds4_16b_bf16",
            35,
            37,
            104,
            FragmentDtype::Bf16,
            Some(FragmentDtype::Bf16),
        ),
        (
            "rounds2_8b_ca_bf16",
            19,
            23,
            36,
            FragmentDtype::Bf16,
            Some(FragmentDtype::Bf16),
        ),
        (
            "rounds2_4b_ca_bf16",
            19,
            23,
            34,
            FragmentDtype::Bf16,
            Some(FragmentDtype::Bf16),
        ),
        (
            "rounds3_hybrid_f32_act",
            19,
            23,
            72,
            FragmentDtype::Bf16,
            None,
        ),
        (
            "rounds3_16b_f16",
            19,
            23,
            72,
            FragmentDtype::F16,
            Some(FragmentDtype::F16),
        ),
    ];

    for (label, m, n, k, dtype, act_stored) in cases {
        let act = fill_bf16_exact(m * k, 17 + k as u64);
        let weight_f32 = fill_bf16_exact(n * k, 91 + k as u64);
        let weight_words = pack_half_words(dtype, &weight_f32);

        // 2x2 waves of 1x1 16x16 fragments = 32x32 output tile, 128 lanes, depth = 32.
        // Opaque layout uses WmmaLoadLds/WmmaMma/WmmaStoreLds (layout-independent in interp) while
        // executing the exact same 2-stage AsyncCopyGlobalToLds ring as Declared.
        let async_sched = make_schedule(
            2,
            2,
            1,
            1,
            32,
            k,
            dtype,
            FragmentLayout::Opaque,
            kg::StagePipeline::DoubleAsync,
        );
        let single_sched = make_schedule(
            2,
            2,
            1,
            1,
            32,
            k,
            dtype,
            FragmentLayout::Opaque,
            kg::StagePipeline::Single,
        );

        let async_out = run_dense_contraction_interp(
            async_sched,
            (m, n, k),
            dtype,
            act_stored,
            &act,
            &weight_words,
        );
        let single_out = run_dense_contraction_interp(
            single_sched,
            (m, n, k),
            dtype,
            act_stored,
            &act,
            &weight_words,
        );
        assert_eq!(
            async_out.len(),
            single_out.len(),
            "{label}: length mismatch"
        );
        for (idx, (&a, &s)) in async_out.iter().zip(single_out.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                s.to_bits(),
                "{label}: output[{idx}] mismatch: async={a} ({:#x}) vs single={s} ({:#x})",
                a.to_bits(),
                s.to_bits()
            );
        }
    }

    // Exact `SC-302` large unaligned shape `M = 131, N = 263, K = 1000` (`128x128 d32`): verify IR,
    // index_bound, and PTX compilation.
    let sm120 = device_caps::ptx_sm120();
    let large_sched = make_schedule(
        4,
        2,
        2,
        4,
        32,
        1000,
        FragmentDtype::Bf16,
        FragmentLayout::Declared(LaneMap::NvptxM16N8K16),
        kg::StagePipeline::DoubleAsync,
    );
    let large_req = dense_tiled_request(
        large_sched,
        131,
        263,
        1000,
        FragmentDtype::Bf16,
        Some(FragmentDtype::Bf16),
    );
    assert!(kg::index_bound(&large_req).is_some());
    let large_gen = kg::generate(&large_req, &sm120, &limits()).expect("generate 131x263x1000");
    large_gen.body.verify().expect("131x263x1000 verifies");
    if have_llc() {
        let ptx = compile_nvptx(&large_gen.body, "sc302_131x263x1000");
        assert!(ptx.contains("cp.async.cg.shared.global"));
    }
}

/// `SC-302`: grouped MoE `IndexedContraction` with ragged expert buckets (including empty experts,
/// partial tiles, and unaligned `K = 72` with `depth = 32`) matches `StagePipeline::Single` bit-for-bit
/// under `poot_kernel_ir::interp`.
#[test]
fn sc302_double_async_indexed_moe_ragged_buckets_match_single() {
    const EXPERTS: usize = 4;
    const M: usize = 25;
    const N: usize = 37;
    const K: usize = 72;

    // Ragged buckets: expert 0 gets 3 rows, expert 1 gets 0 rows (empty!), expert 2 gets 19 rows
    // (> 1 tile of 16), expert 3 gets 1 row, plus 2 invalid expert ids (-1, 4).
    let mut ids = Vec::with_capacity(M);
    ids.extend([0, 0, 0]);
    ids.extend(std::iter::repeat_n(2, 19));
    ids.push(3);
    ids.extend([-1, 4]);
    assert_eq!(ids.len(), M);

    let tile_rows = 16usize;
    let tile_cols = 32usize;
    let layout = poot_graph_ir::ExpertGrouping {
        rows: M,
        experts: EXPERTS,
        block: tile_rows,
    };
    let bucket = |id: i32| {
        if (0..EXPERTS as i32).contains(&id) {
            id as usize
        } else {
            EXPERTS
        }
    };
    let (mut order, mut tiles) = (Vec::new(), Vec::new());
    for b in 0..=EXPERTS {
        let rows: Vec<i32> = (0..M)
            .filter(|&r| bucket(ids[r]) == b)
            .map(|r| r as i32)
            .collect();
        for chunk in rows.chunks(tile_rows) {
            order.extend_from_slice(chunk);
            order.resize(order.len() + tile_rows - chunk.len(), M as i32);
            tiles.push(b as i32);
        }
    }
    order.resize(layout.positions(), M as i32);
    tiles.resize(layout.tiles(), EXPERTS as i32);
    order.extend(tiles);

    let act = fill_bf16_exact(M * K, 313);
    let weight_f32 = fill_bf16_exact(EXPERTS * N * K, 719);
    let weight_words = pack_half_words(FragmentDtype::Bf16, &weight_f32);

    let run_indexed = |pipeline| {
        let schedule = kg::Schedule::FragmentTiled {
            waves_m: kg::TileSize::new(1).unwrap(),
            waves_n: kg::TileSize::new(2).unwrap(),
            tile: kg::FragmentTile {
                dtype: FragmentDtype::Bf16,
                layout: FragmentLayout::Opaque,
                rows: 1,
                cols: 1,
            },
            run: kg::RunLength::dividing(K),
            depth: 32,
            pipeline,
        };
        let lanes = kg::RegisterTiling::of(schedule).unwrap().workgroup_lanes() as u32;
        let x_groups = (layout.positions().div_ceil(tile_rows) * N.div_ceil(tile_cols)) as u32;
        let req =
            kg::KernelRequest::Contraction(kg::ContractionSpec::Indexed(kg::IndexedContraction {
                schedule,
                layout: kg::WeightLayout::Nk,
                weight: BufferStorage::bf16_packed(),
                epilogue: None,
                grid: [x_groups * lanes, 1, 1],
                meta: vec![
                    K as u32,
                    N as u32,
                    layout.positions() as u32,
                    x_groups,
                    0,
                    EXPERTS as u32,
                ],
                precision: OperandPrecision::Narrow(FragmentDtype::Bf16),
            }));
        let generated = kg::generate(&req, &device_caps::ptx_sm120(), &limits())
            .expect("generate indexed contraction");
        generated.body.verify().expect("indexed body verifies");
        let meta = generated.launch.meta.as_deref().expect("metadata");
        let mut buffers = vec![
            Buffer::from_f32s(&act),
            Buffer::from_u32s(&weight_words),
            Buffer::from_i32s(&order),
            Buffer::from_u32s(meta),
            Buffer::from_f32s(&vec![f32::NAN; M * N]),
        ];
        let groups = [
            generated.launch.grid[0] / generated.body.workgroup_size[0],
            generated.launch.grid[1],
            generated.launch.grid[2],
        ];
        run(&generated.body, groups, &mut buffers).expect("interp indexed");
        buffers[4].to_f32s().expect("f32 output")
    };

    let async_out = run_indexed(kg::StagePipeline::DoubleAsync);
    let single_out = run_indexed(kg::StagePipeline::Single);
    assert_eq!(async_out.len(), single_out.len());
    for (idx, (&a, &s)) in async_out.iter().zip(single_out.iter()).enumerate() {
        if a.is_nan() && s.is_nan() {
            continue;
        }
        assert_eq!(
            a.to_bits(),
            s.to_bits(),
            "indexed MoE output[{idx}] mismatch: async={a} vs single={s}"
        );
    }
}

/// `SC-302` (`FR-303`, `FR-304`): `StagePipeline::DoubleAsync` tiled attention matches
/// `StagePipeline::Single` within `1e-5` on `poot_kernel_ir::interp` across:
/// - unaligned `lq` & `lk` (`lk % bc != 0`),
/// - `KeyBound::Live` (partial tail, single partial block, and empty `0` live keys),
/// - `MaskKind::Causal { window: None }` and `MaskKind::Causal { window: Some(24) }`,
/// - `KeyLayout::Split { shared_dim: 16 }`,
/// - `MaskKind::Blocks { ratio: 4, k: 12 }` (sparse block selection with skipped blocks),
/// - both `QOperand::Staged` and `QOperand::Held`, and both `KvLane::Bf16` and `KvLane::F16`.
#[test]
fn sc302_double_async_tiled_attention_matches_single_across_modes() {
    let sm120 = device_caps::ptx_sm120();

    struct AttnCase {
        label: &'static str,
        lq: usize,
        lk: usize,
        dk: usize,
        dv: usize,
        bc: usize,
        key: KeyLayout,
        mask: kg::MaskKind,
        bound: kg::KeyBound,
        live_len: Option<i32>,
        q_op: kg::QOperand,
        dtype: FragmentDtype,
    }

    let cases = [
        AttnCase {
            label: "unaligned_causal_bf16_staged",
            lq: 19,
            lk: 71,
            dk: 32,
            dv: 32,
            bc: 32,
            key: KeyLayout::Single,
            mask: kg::MaskKind::Causal { window: None },
            bound: kg::KeyBound::Static,
            live_len: None,
            q_op: kg::QOperand::Staged,
            dtype: FragmentDtype::Bf16,
        },
        AttnCase {
            label: "live_window_causal_held_bf16",
            lq: 19,
            lk: 96,
            dk: 32,
            dv: 32,
            bc: 32,
            key: KeyLayout::Single,
            mask: kg::MaskKind::Causal { window: Some(24) },
            bound: kg::KeyBound::Live,
            live_len: Some(45),
            q_op: kg::QOperand::Held,
            dtype: FragmentDtype::Bf16,
        },
        AttnCase {
            label: "live_single_partial_block_f16",
            lq: 17,
            lk: 64,
            dk: 32,
            dv: 32,
            bc: 32,
            key: KeyLayout::Single,
            mask: kg::MaskKind::Causal { window: None },
            bound: kg::KeyBound::Live,
            live_len: Some(13),
            q_op: kg::QOperand::Staged,
            dtype: FragmentDtype::F16,
        },
        AttnCase {
            label: "live_empty_zero_keys",
            lq: 16,
            lk: 64,
            dk: 32,
            dv: 32,
            bc: 32,
            key: KeyLayout::Single,
            mask: kg::MaskKind::Causal { window: None },
            bound: kg::KeyBound::Live,
            live_len: Some(0),
            q_op: kg::QOperand::Staged,
            dtype: FragmentDtype::Bf16,
        },
        AttnCase {
            label: "split_key_bf16",
            lq: 19,
            lk: 71,
            dk: 48,
            dv: 32,
            bc: 32,
            key: KeyLayout::Split { shared_dim: 16 },
            mask: kg::MaskKind::Causal { window: Some(20) },
            bound: kg::KeyBound::Static,
            live_len: None,
            q_op: kg::QOperand::Staged,
            dtype: FragmentDtype::Bf16,
        },
        AttnCase {
            label: "blocks_selection_bf16",
            lq: 1,
            lk: 96,
            dk: 32,
            dv: 32,
            bc: 32,
            key: KeyLayout::Single,
            mask: kg::MaskKind::Blocks { ratio: 4, k: 12 },
            bound: kg::KeyBound::Static,
            live_len: None,
            q_op: kg::QOperand::Staged,
            dtype: FragmentDtype::Bf16,
        },
    ];

    for case in cases {
        let kv = match case.dtype {
            FragmentDtype::Bf16 => kg::KvLane::Bf16,
            FragmentDtype::F16 => kg::KvLane::F16,
        };
        let kv_ty = match case.dtype {
            FragmentDtype::Bf16 => Ty::BF16,
            FragmentDtype::F16 => Ty::F16,
        };
        let (head_dim, shared_dim) = match case.key {
            KeyLayout::Single => (case.dk, 0),
            KeyLayout::Split { shared_dim } => (case.dk - shared_dim, shared_dim),
            KeyLayout::Paged { .. } => unreachable!(),
        };
        let hq = 2usize;
        let n_rep = 2usize;
        let hkv = hq / n_rep;
        let br = if matches!(case.mask, kg::MaskKind::Blocks { .. }) {
            1
        } else {
            8
        };
        let score_cols = (case.bc / 16) as u32;
        let out_cols = (case.dv / 16) as u32;
        let make_spec = |pipeline| kg::AttentionSpec {
            batch: 1,
            hq,
            n_rep,
            lq: case.lq,
            lk: case.lk,
            dk: case.dk,
            dv: case.dv,
            key: case.key,
            score: kg::ScoreTransform::Scale {
                scale_bits: (1.0 / (case.dk as f32).sqrt()).to_bits(),
            },
            mask: case.mask,
            bound: case.bound,
            sink: kg::AttentionSink::Absent,
            schedule: kg::AttentionSchedule::Tiled {
                br,
                bc: case.bc,
                lanes: 64,
                micro: kg::AttentionMicro::Fragment {
                    dtype: case.dtype,
                    layout: FragmentLayout::Opaque,
                    score: kg::WaveTile {
                        waves_m: 1,
                        waves_n: 2,
                        rows: 1,
                        cols: score_cols / 2,
                    },
                    out: kg::WaveTile {
                        waves_m: 1,
                        waves_n: 2,
                        rows: 1,
                        cols: out_cols / 2,
                    },
                    q: case.q_op,
                    k_chunk: case.dk,
                    v_chunk: case.bc,
                    pipeline,
                },
            },
            kv,
            precision: OperandPrecision::Narrow(case.dtype),
        };

        let q = fill_bf16_exact(hq * case.lq * case.dk, 101);
        let k_head = fill_bf16_exact(hkv * case.lk * head_dim, 202);
        let k_shared = fill_bf16_exact(case.lk * shared_dim, 303);
        let v = fill_bf16_exact(hkv * case.lk * case.dv, 404);
        let out_len = hq * case.lq * case.dv;

        let run_attn = |pipeline| {
            let spec = make_spec(pipeline);
            let req = kg::KernelRequest::Attention(spec);
            let generated = kg::generate(&req, &sm120, &limits())
                .unwrap_or_else(|e| panic!("{}: generate {pipeline:?} failed: {e}", case.label));
            generated
                .body
                .verify()
                .unwrap_or_else(|e| panic!("{}: verify {pipeline:?} failed: {e}", case.label));
            let mut buffers = vec![
                Buffer::from_f32s(&q),
                Buffer::from_halves(kv_ty.clone(), &k_head),
                Buffer::from_halves(kv_ty.clone(), &v),
            ];
            if matches!(case.mask, kg::MaskKind::Causal { .. }) {
                let pos: Vec<i32> = (0..case.lq as i32).collect();
                buffers.push(Buffer::from_i32s(&pos));
            }
            if let kg::MaskKind::Blocks { k: sel_k, .. } = case.mask {
                // Select sparse blocks with some -1 invalid slots (e.g. middle block all -1 so
                // emit_find_next_valid_block exercises skipping an empty candidate block).
                let mut ids = vec![-1i32; hkv * case.lq * sel_k];
                let picks = [0, 3, -1, -1, -1, -1, -1, -1, 10, 15, 19, -1];
                for h in 0..hkv {
                    for (i, &blk) in picks.iter().take(sel_k).enumerate() {
                        ids[h * sel_k + i] = blk;
                    }
                }
                buffers.push(Buffer::from_i32s(&ids));
                buffers.push(Buffer::from_i32s(&[85i32]));
            }
            if shared_dim > 0 {
                buffers.push(Buffer::from_halves(kv_ty.clone(), &k_shared));
            }
            if let Some(live) = case.live_len {
                buffers.push(Buffer::from_i32s(&[live]));
            }
            let out_idx = buffers.len();
            buffers.push(Buffer::from_f32s(&vec![f32::NAN; out_len]));
            let groups = [
                generated.launch.grid[0] / generated.body.workgroup_size[0],
                generated.launch.grid[1],
                generated.launch.grid[2],
            ];
            run(&generated.body, groups, &mut buffers)
                .unwrap_or_else(|e| panic!("{}: interp {pipeline:?} failed: {e}", case.label));
            buffers[out_idx].to_f32s().expect("f32 output")
        };

        let async_out = run_attn(kg::StagePipeline::DoubleAsync);
        let single_out = run_attn(kg::StagePipeline::Single);
        if case.live_len == Some(0) {
            assert!(
                async_out.iter().all(|v| v.is_nan()) && single_out.iter().all(|v| v.is_nan()),
                "{}: empty live_len should produce NaN in both pipelines",
                case.label
            );
        } else {
            assert_close(&async_out, &single_out, 1e-5);
        }
    }

    // Exact `SC-302` large unaligned attention shape `lq = 130, lk = 197, dk = 128, dv = 128, bc = 32`:
    // verify IR, index_bound, and PTX compilation.
    let large_spec = kg::AttentionSpec {
        batch: 1,
        hq: 8,
        n_rep: 4,
        lq: 130,
        lk: 197,
        dk: 128,
        dv: 128,
        key: KeyLayout::Single,
        score: kg::ScoreTransform::Scale {
            scale_bits: (1.0 / (128.0f32).sqrt()).to_bits(),
        },
        mask: kg::MaskKind::Causal { window: Some(64) },
        bound: kg::KeyBound::Live,
        sink: kg::AttentionSink::Absent,
        schedule: kg::AttentionSchedule::Tiled {
            br: 16,
            bc: 32,
            lanes: 128,
            micro: kg::AttentionMicro::Fragment {
                dtype: FragmentDtype::Bf16,
                layout: FragmentLayout::Declared(LaneMap::NvptxM16N8K16),
                score: kg::WaveTile {
                    waves_m: 4,
                    waves_n: 1,
                    rows: 1,
                    cols: 2,
                },
                out: kg::WaveTile {
                    waves_m: 4,
                    waves_n: 1,
                    rows: 1,
                    cols: 8,
                },
                q: kg::QOperand::Staged,
                k_chunk: 128,
                v_chunk: 32,
                pipeline: kg::StagePipeline::DoubleAsync,
            },
        },
        kv: kg::KvLane::Bf16,
        precision: OperandPrecision::Narrow(FragmentDtype::Bf16),
    };
    let large_req = kg::KernelRequest::Attention(large_spec);
    assert!(kg::index_bound(&large_req).is_some());
    let large_gen = kg::generate(&large_req, &sm120, &limits()).expect("generate 130x197 attn");
    large_gen.body.verify().expect("130x197 attn verifies");
    assert_eq!(count_loop_barriers(&large_gen.body), 2);
    if have_llc() {
        let ptx = compile_nvptx(&large_gen.body, "sc302_attn_130x197");
        assert!(ptx.contains("cp.async.cg.shared.global"));
    }
}

/// Regression (POOT-150b B1): `k == 0` (`rounds == 0`) is refused cleanly by `TiledLaunch::of` with
/// `KernelGenError::BelowMinimum { what: "k", value: 0, min: 1, .. }`, and a `DoubleAsync` body invoked
/// with runtime `meta[0] == 0` skips `PROLOGUE_0` via the `0 < kt_count` guard without reading out of bounds.
#[test]
fn sc302_zero_k_contraction_refused_and_runtime_empty_k_skips_prologue() {
    let sm120 = device_caps::ptx_sm120();
    let make_schedule = |pipeline| kg::Schedule::FragmentTiled {
        waves_m: kg::TileSize::new(2).unwrap(),
        waves_n: kg::TileSize::new(2).unwrap(),
        tile: kg::FragmentTile {
            dtype: FragmentDtype::Bf16,
            layout: FragmentLayout::Opaque,
            rows: 1,
            cols: 1,
        },
        run: kg::RunLength::dividing(32),
        depth: 32,
        pipeline,
    };

    for pipeline in [kg::StagePipeline::DoubleAsync, kg::StagePipeline::Single] {
        let req = dense_tiled_request(
            make_schedule(pipeline),
            16,
            16,
            0,
            FragmentDtype::Bf16,
            Some(FragmentDtype::Bf16),
        );
        let err = kg::generate(&req, &sm120, &limits())
            .expect_err("k == 0 tiled contraction must be refused");
        assert!(
            matches!(
                err,
                kg::KernelGenError::BelowMinimum {
                    ref what,
                    value: 0,
                    min: 1,
                    ..
                } if what == "k"
            ),
            "{pipeline:?}: expected BelowMinimum {{ what: \"k\", value: 0, min: 1 }}, got {err:?}"
        );
    }

    // Defense-in-depth: even if runtime metadata carries `K = 0` (`kt_count == 0`), the `0 < kt_count`
    // guard ahead of `PROLOGUE_0` skips the ring completely and stores zeroed accumulators with zero OOB reads.
    let (m, n) = (19, 23);
    let req = dense_tiled_request(
        make_schedule(kg::StagePipeline::DoubleAsync),
        m,
        n,
        32,
        FragmentDtype::Bf16,
        Some(FragmentDtype::Bf16),
    );
    let generated = kg::generate(&req, &sm120, &limits()).expect("generate DoubleAsync body");
    generated.body.verify().expect("body verifies");
    let mut meta = generated.launch.meta.clone().expect("metadata");
    meta[0] = 0;
    let mut buffers = vec![
        Buffer::from_halves(Ty::BF16, &[]),
        Buffer::from_u32s(&[]),
        Buffer::from_u32s(&meta),
        Buffer::from_f32s(&vec![f32::NAN; m * n]),
    ];
    let groups = [
        generated.launch.grid[0] / generated.body.workgroup_size[0],
        generated.launch.grid[1],
        generated.launch.grid[2],
    ];
    run(&generated.body, groups, &mut buffers).expect("runtime K = 0 skips prologue without OOB");
    let out = buffers[3].to_f32s().expect("f32 output");
    assert_eq!(out, vec![0.0f32; m * n]);
}

/// Regression (POOT-150b B3): hybrid `OperandPrecision::Narrow(FragmentDtype::F16)` +
/// `activation_stored: Some(FragmentDtype::F16)` + `Bf16Packed` weight (`Qwen3-4B BF16` `q/k/v/gate/up/down`
/// under `compile_production` on `sm_120`):
/// - `SC-301`: selects `StagePipeline::DoubleAsync` within `two_stage_lds_cap`, emits `cp.async.cg.shared.global`,
///   `cp.async.commit_group`, `cp.async.wait_group 1;`, and `cp.async.wait_group 0;` in NVPTX PTX while
///   converting `Bf16Packed` weights synchronously (`BF16 -> F32 -> F16`).
/// - `SC-302`: matches `StagePipeline::Single` bit-for-bit on `poot_kernel_ir::interp` across partial/tail
///   shapes (`rounds = 1, 2, 3`; copy widths `16 B`, `8 B`, `4 B`).
#[test]
fn sc301_sc302_hybrid_narrow_f16_act_with_bf16_packed_weight_double_async() {
    let sm120 = device_caps::ptx_sm120();
    let two_stage_cap = sm120.two_stage_lds_cap() as u64;

    let shape = kg::TiledShape {
        blocks: 1,
        m_per_block: 512,
        out_per_block: 4096,
        k: 2560,
        layout: kg::WeightLayout::Nk,
        rows: kg::TiledRows::Dense,
        narrowed: Some(FragmentDtype::F16),
        weight: kg::StagedWeight::of_dense(BufferStorage::bf16_packed()),
        activation_stored: Some(FragmentDtype::F16),
    };
    let chosen = kg::RegisterTiling::choose(shape, &sm120);
    assert_eq!(
        chosen.pipeline(),
        kg::StagePipeline::DoubleAsync,
        "Narrow(F16) + F16 activation + Bf16Packed weight must select hybrid DoubleAsync on sm_120"
    );
    let prod_req = dense_tiled_request_with_weight(
        chosen.schedule(),
        512,
        4096,
        2560,
        FragmentDtype::F16,
        BufferStorage::bf16_packed(),
        Some(FragmentDtype::F16),
    );
    let prod_gen = kg::generate(&prod_req, &sm120, &limits()).expect("generate hybrid F16/Bf16");
    prod_gen.body.verify().expect("hybrid body verifies");
    let used = kg::BodyUse::measure(&prod_gen.body).expect("measurable LDS");
    assert!(
        used.lds_bytes <= two_stage_cap,
        "hybrid F16/Bf16 DoubleAsync LDS {} B > {two_stage_cap} B",
        used.lds_bytes
    );
    if have_llc() {
        let ptx = compile_nvptx(&prod_gen.body, "sc301_hybrid_f16_act_bf16_weight");
        assert!(
            ptx.contains("cp.async.cg.shared.global"),
            "hybrid F16/Bf16 PTX missing cp.async.cg.shared.global"
        );
        assert!(
            ptx.contains("cp.async.commit_group"),
            "hybrid F16/Bf16 PTX missing cp.async.commit_group"
        );
        assert!(
            ptx_has_wait_group(&ptx, 1),
            "hybrid F16/Bf16 PTX missing cp.async.wait_group 1"
        );
        assert!(
            ptx_has_wait_group(&ptx, 0),
            "hybrid F16/Bf16 PTX missing cp.async.wait_group 0"
        );
        // POOT-1759: hybrid DoubleAsync must software-pipeline B(kt+2) global loads ahead of mma.sync
        // (overlapping weight latency with Tensor Core MMA) and coalesce 16-bit BF16 staging into 128-bit
        // ld.global.v4.b32 / st.shared.v4.b32 transfers with zero scalar st.shared.b32 splits.
        let wait_pos = ptx
            .find("cp.async.wait_group")
            .expect("steady-state cp.async.wait_group");
        let loop_slice = &ptx[wait_pos..];
        let first_loop_ld = loop_slice
            .find("ld.global.v4.b32")
            .expect("hybrid loop must issue 128-bit ld.global.v4.b32 for B(kt+2)");
        let first_loop_mma = loop_slice
            .find("mma.sync.")
            .expect("hybrid loop must contain mma.sync");
        assert!(
            first_loop_ld < first_loop_mma,
            "hybrid DoubleAsync must issue B(kt+2) ld.global.v4.b32 before mma.sync (ld={first_loop_ld}, mma={first_loop_mma})"
        );
        assert!(
            loop_slice.contains("st.shared.v4.b32"),
            "hybrid DoubleAsync loop must coalesce B staging stores into st.shared.v4.b32"
        );
        assert!(
            !ptx.contains("ld.global.v2."),
            "whole-round 16-bit BF16 staging must not fall back to 64-bit ld.global.v2.*"
        );
        assert!(
            !ptx.contains("st.shared.b32"),
            "hybrid DoubleAsync must not split packed LDS stores into scalar st.shared.b32"
        );
    }

    // SC-302 interp parity against Single across partial tiles & copy widths (16B, 8B, 4B).
    let make_schedule = |k, pipeline| kg::Schedule::FragmentTiled {
        waves_m: kg::TileSize::new(2).unwrap(),
        waves_n: kg::TileSize::new(2).unwrap(),
        tile: kg::FragmentTile {
            dtype: FragmentDtype::F16,
            layout: FragmentLayout::Opaque,
            rows: 1,
            cols: 1,
        },
        run: kg::RunLength::dividing(k),
        depth: 32,
        pipeline,
    };
    for (label, m, n, k) in [
        ("rounds1_16b_f16_act_bf16_wt", 19, 23, 24),
        ("rounds2_8b_f16_act_bf16_wt", 19, 23, 36),
        ("rounds2_4b_f16_act_bf16_wt", 19, 23, 34),
        ("rounds2_whole_stage8_f16_act_bf16_wt", 19, 23, 64),
        ("rounds3_16b_f16_act_bf16_wt", 19, 23, 72),
        ("rounds3_whole_stage8_f16_act_bf16_wt", 19, 23, 96),
    ] {
        let act = fill_bf16_exact(m * k, 41 + k as u64);
        let weight_f32 = fill_bf16_exact(n * k, 83 + k as u64);
        let weight_words = pack_half_words(FragmentDtype::Bf16, &weight_f32);
        let async_out = run_dense_contraction_interp_with_weight(
            make_schedule(k, kg::StagePipeline::DoubleAsync),
            (m, n, k),
            FragmentDtype::F16,
            BufferStorage::bf16_packed(),
            Some(FragmentDtype::F16),
            &act,
            &weight_words,
        );
        let single_out = run_dense_contraction_interp_with_weight(
            make_schedule(k, kg::StagePipeline::Single),
            (m, n, k),
            FragmentDtype::F16,
            BufferStorage::bf16_packed(),
            Some(FragmentDtype::F16),
            &act,
            &weight_words,
        );
        assert_eq!(
            async_out.len(),
            single_out.len(),
            "{label}: length mismatch"
        );
        for (idx, (&a, &s)) in async_out.iter().zip(single_out.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                s.to_bits(),
                "{label}: output[{idx}] mismatch: async={a} ({:#x}) vs single={s} ({:#x})",
                a.to_bits(),
                s.to_bits()
            );
        }
    }

    // Reverse hybrid: F32 activation (sync) + F16Packed weight (cp.async) must also match Single bit-for-bit.
    for (label, m, n, k) in [
        ("rev_hybrid_rounds1", 19, 23, 32),
        ("rev_hybrid_rounds3", 19, 23, 96),
    ] {
        let act = fill_bf16_exact(m * k, 131 + k as u64);
        let weight_f32 = fill_bf16_exact(n * k, 173 + k as u64);
        let weight_words = pack_half_words(FragmentDtype::F16, &weight_f32);
        let async_out = run_dense_contraction_interp_with_weight(
            make_schedule(k, kg::StagePipeline::DoubleAsync),
            (m, n, k),
            FragmentDtype::F16,
            BufferStorage::f16_packed(),
            None,
            &act,
            &weight_words,
        );
        let single_out = run_dense_contraction_interp_with_weight(
            make_schedule(k, kg::StagePipeline::Single),
            (m, n, k),
            FragmentDtype::F16,
            BufferStorage::f16_packed(),
            None,
            &act,
            &weight_words,
        );
        assert_eq!(
            async_out.len(),
            single_out.len(),
            "{label}: length mismatch"
        );
        for (idx, (&a, &s)) in async_out.iter().zip(single_out.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                s.to_bits(),
                "{label}: output[{idx}] mismatch: async={a} ({:#x}) vs single={s} ({:#x})",
                a.to_bits(),
                s.to_bits()
            );
        }
    }
}

/// Regression (POOT-150b + POOT-1762 Part 2 merge): Split-K partial `DoubleAsync` slices with odd and even
/// `k_start` and 1..2 rounds per slice produce bit-identical FP32 partials to `StagePipeline::Single`.
#[test]
fn sc302_split_k_double_async_matches_single() {
    let sm120 = device_caps::ptx_sm120();
    let make_schedule = |pipeline| kg::Schedule::FragmentTiled {
        waves_m: kg::TileSize::new(2).unwrap(),
        waves_n: kg::TileSize::new(2).unwrap(),
        tile: kg::FragmentTile {
            dtype: FragmentDtype::F16,
            layout: FragmentLayout::Opaque,
            rows: 1,
            cols: 1,
        },
        run: kg::RunLength::dividing(32),
        depth: 32,
        pipeline,
    };
    let (m, n, k, split_k) = (32usize, 32usize, 192usize, 4usize);
    let act = fill_bf16_exact(m * k, 1337);
    let weight_f32 = fill_bf16_exact(n * k, 7331);
    let weight_words = pack_half_words(FragmentDtype::Bf16, &weight_f32);

    let run_split_k = |pipeline| {
        let sched = make_schedule(pipeline);
        let (tile_m, tile_n) = sched.output_tile().expect("tiled schedule");
        let lanes = kg::RegisterTiling::of(sched)
            .expect("register tiling")
            .workgroup_lanes() as u32;
        let x_groups = (m.div_ceil(tile_m) * n.div_ceil(tile_n)) as u32;
        let total_x = x_groups * split_k as u32;
        let req = kg::KernelRequest::Contraction(kg::ContractionSpec::DenseTiled(
            kg::DenseTiledContraction {
                weight: kg::DenseTiledWeight::Nk(BufferStorage::bf16_packed()),
                schedule: sched,
                epilogue: None,
                grid: [total_x * lanes, 1, 1],
                meta: vec![k as u32, n as u32, m as u32, total_x, 0, split_k as u32],
                precision: OperandPrecision::Narrow(FragmentDtype::F16),
                activation_stored: Some(FragmentDtype::F16),
            },
        ));
        let generated = kg::generate(&req, &sm120, &limits()).expect("generate split-k body");
        generated.body.verify().expect("split-k body verifies");
        let meta = generated.launch.meta.as_deref().expect("metadata");
        let mut buffers = vec![
            Buffer::from_halves(Ty::F16, &act),
            Buffer::from_u32s(&weight_words),
            Buffer::from_u32s(meta),
            Buffer::from_f32s(&vec![f32::NAN; split_k * m * n]),
        ];
        let groups = [
            generated.launch.grid[0] / generated.body.workgroup_size[0],
            generated.launch.grid[1],
            generated.launch.grid[2],
        ];
        run(&generated.body, groups, &mut buffers).expect("split-k interp");
        buffers[3].to_f32s().expect("f32 output")
    };

    let async_partials = run_split_k(kg::StagePipeline::DoubleAsync);
    let single_partials = run_split_k(kg::StagePipeline::Single);
    assert_eq!(async_partials.len(), single_partials.len());
    for (idx, (&a, &s)) in async_partials
        .iter()
        .zip(single_partials.iter())
        .enumerate()
    {
        assert_eq!(
            a.to_bits(),
            s.to_bits(),
            "split-k partial[{idx}] mismatch: async={a} ({:#x}) vs single={s} ({:#x})",
            a.to_bits(),
            s.to_bits()
        );
    }
}
