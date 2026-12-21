//! The block-selected attention kernel (POOT-1143 stage 3) on the kernel-IR reference interpreter, no GPU:
//! against an independent f64 attention over exactly the keys the selection names (its selected blocks and the
//! query's own unfinished block), and against the dense attention under the mask those keys make. Every row
//! builds its body through `generate`, the one seam the planner uses.
//!
//! Mutations (applied once to `attention/clustered.rs`, observed red, restored): the unfinished block's start
//! read as `pos / ratio * ratio` (one block early); the `-1` id padding read as block 0; the causal bound
//! dropped; the selected block's offset dropped (every position of a block read as its first).

use std::num::NonZeroUsize;

use poot_graph_ir::test_support::selected_attention::{Case, cases};
use poot_kernel_ir::interp::{Buffer, run};
use poot_kernelgen as kg;

fn limits() -> kg::BodyLimits {
    kg::BodyLimits {
        max_instructions: NonZeroUsize::new(1 << 20).unwrap(),
        max_locals: NonZeroUsize::new(1 << 20).unwrap(),
    }
}

/// The clustered walk a head `d` wide takes: one lane per channel up to a cluster of 32 lanes, past that each
/// lane owns a run of `d / 32` channels.
fn walk_for(d: usize) -> kg::KeyWalk {
    let cluster = d.next_power_of_two().min(32);
    kg::KeyWalk {
        cluster,
        run: d.div_ceil(cluster),
    }
}

/// Run the generated kernel on the interpreter and return its output: the streaming schedule, or with `splits`
/// the split-KV stage one over the candidates and the combine after it (the scratch arrives poisoned with NaN,
/// as an arena slot's stale contents).
fn interpret(
    case: &Case,
    lanes: usize,
    splits: Option<usize>,
    q: &[f32],
    k: &[f32],
    v: &[f32],
) -> Vec<f32> {
    let d = case.d;
    let spec = kg::AttentionSpec {
        kv: poot_kernelgen::KvLane::F32,
        batch: case.batch,
        hq: case.hq,
        n_rep: case.n_rep,
        lq: case.lq,
        lk: case.lk,
        dk: d,
        dv: d,
        key: poot_graph_ir::KeyLayout::Single,
        score: kg::ScoreTransform::Scale {
            scale_bits: (1.0 / (d as f32).sqrt()).to_bits(),
        },
        mask: kg::MaskKind::Blocks {
            ratio: case.ratio,
            k: case.k,
        },
        bound: kg::KeyBound::Static,
        sink: kg::AttentionSink::Absent,
        schedule: match splits {
            None => kg::AttentionSchedule::Streaming {
                lanes,
                walk: walk_for(d),
            },
            Some(splits) => kg::AttentionSchedule::SplitKv {
                lanes,
                splits,
                min_units: 1,
                walk: walk_for(d),
            },
        },
        precision: poot_graph_ir::OperandPrecision::Exact,
    };
    let generated = generate_request(&spec);
    let out_len = case.batch * case.hq * case.lq * d;
    let groups = |launch: &kg::KernelLaunch| {
        [
            launch.grid[0] / lanes as u32,
            launch.grid[1],
            launch.grid[2],
        ]
    };
    let mut buffers = vec![
        Buffer::from_f32s(q),
        Buffer::from_f32s(k),
        Buffer::from_f32s(v),
        Buffer::from_i32s(&case.ids),
        Buffer::from_i32s(&case.pos),
    ];
    match splits {
        None => {
            buffers.push(Buffer::from_f32s(&vec![f32::NAN; out_len]));
            run(&generated.body, groups(&generated.launch), &mut buffers).unwrap();
            buffers[5].to_f32s().unwrap()
        }
        Some(_) => {
            let combine_spec =
                kg::AttentionCombineSpec::of(&spec).expect("a split schedule combines");
            let combine = kg::generate(
                &kg::KernelRequest::AttentionCombine(combine_spec),
                &poot_test_util::device_caps::wgpu_rdna3_igpu(),
                &limits(),
            )
            .expect("the combine generates");
            buffers.push(Buffer::from_f32s(&vec![
                f32::NAN;
                spec.partial_elems()
                    .expect("partials")
            ]));
            run(&generated.body, groups(&generated.launch), &mut buffers).unwrap();
            let mut combine_buffers = vec![
                std::mem::replace(&mut buffers[5], Buffer::from_f32s(&[])),
                Buffer::from_f32s(&vec![f32::NAN; out_len]),
            ];
            run(&combine.body, groups(&combine.launch), &mut combine_buffers).unwrap();
            combine_buffers[1].to_f32s().unwrap()
        }
    }
}

fn generate_request(spec: &kg::AttentionSpec) -> kg::Generated {
    kg::generate(
        &kg::KernelRequest::Attention(spec.clone()),
        &poot_test_util::device_caps::wgpu_rdna3_igpu(),
        &limits(),
    )
    .expect("the selected attention request generates")
}

fn assert_matches_reference(label: &str, case: &Case, lanes: usize, splits: Option<usize>) {
    let [q, k, v] = case.operands(1);
    let got = interpret(case, lanes, splits, &q, &k, &v);
    let want = case.reference(&q, &k, &v);
    assert_eq!(got.len(), want.len(), "{label}: output length");
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!(
            (f64::from(*g) - w).abs() <= 1e-5 * (1.0 + w.abs()),
            "{label}: output element {i} (row {}, channel {}): got {g}, reference {w}",
            i / case.d,
            i % case.d
        );
    }
}

/// SC-1143-10, the kernel against the independent selection-restricted softmax (design section 5, tier 2):
/// decode and prefill queries, GQA, positions that put the query on a block boundary, inside a block and before
/// the first block completes (an empty selection), `-1` padding after the last selected block, and a
/// selection of every complete block (the dense causal case). A workgroup serves the `n_rep` heads of a
/// key/value head (POOT-1338), its clusters each walking a candidate per step: one cluster of lanes, several,
/// and more clusters than a short row has candidates.
#[test]
fn the_kernel_attends_over_exactly_the_selected_blocks() {
    for case in cases() {
        for lanes in [32, 64, 128] {
            assert_matches_reference(
                &format!("{} on {lanes} lanes", case.label),
                &case,
                lanes,
                None,
            );
        }
        // The candidates divided across workgroups, the last chunk ragged and (with few candidates) empty.
        for splits in [2, 3, 5] {
            for lanes in [32, 64] {
                assert_matches_reference(
                    &format!("{} on {splits} splits, {lanes} lanes", case.label),
                    &case,
                    lanes,
                    Some(splits),
                );
            }
        }
    }

    // Adversarial Streaming verification covering a truly 0-candidate empty query (`pos = 3, ids = [-1; k]`,
    // outputting exact 0.0 instead of NaN), 32-bit block wraparound (`1 << 30`), partial trailing block (`lk = 13`),
    // and `pos >= lk + ratio` isolating `stored: key < lk` from `causal: key <= pos` on a selected block without
    // duplicating the query's unfinished tail block in `ids`.
    let adversarial = Case {
        label: "adversarial empty and overflow".into(),
        batch: 1,
        hq: 12,
        n_rep: 12,
        lq: 5,
        lk: 13,
        d: 32,
        ratio: 4,
        k: 4,
        ids: vec![
            -1,
            -1,
            -1,
            -1, // q0: pos=1, tail [0, 1]
            -1,
            -1,
            -1,
            -1, // q1: pos=3, 0 valid candidates (empty selection)
            0,
            1,
            1 << 30,
            -1, // q2: pos=9, wraparound id 1 << 30, tail [8, 9]
            0,
            1,
            2,
            -1, // q3: pos=12, tail [12], keys 13..15 past lk
            0,
            3,
            4,
            -1, // q4: pos=17, block 3 stored only at 12, block 4 & tail >= lk
        ],
        pos: vec![1, 3, 9, 12, 17],
    };
    let [aq, ak, av] = adversarial.operands(2);
    let agot = interpret(&adversarial, 64, None, &aq, &ak, &av);
    for (idx, val) in agot.iter().enumerate() {
        if (idx / adversarial.d) % adversarial.lq == 1 {
            assert_eq!(*val, 0.0, "empty query q1 element {idx} must be exact 0.0");
        }
    }
    assert_matches_reference(&adversarial.label, &adversarial, 64, None);
}

/// A block of any size is walked a candidate at a time, however a step of clusters falls across it: blocks of
/// 3, 6 and 8, the unfinished block ragged inside a step, equal the reference. Mutation: round the candidate's
/// block offset down to a multiple of four; the blocks of 3 and 6 read the wrong keys and go red.
#[test]
fn a_step_of_clusters_may_cross_a_block() {
    for ratio in [3, 6, 8] {
        let (blocks, k) = (6, 3);
        let lk = ratio * blocks;
        let pos: Vec<i32> = vec![0, 2, 7, 11, 13, lk as i32 - 1, 5, 9, 16, lk as i32 - 2];
        let case = Case {
            label: format!("ratio {ratio}"),
            batch: 2,
            hq: 6,
            n_rep: 3,
            lq: 5,
            lk,
            d: 8,
            ratio,
            k,
            ids: poot_graph_ir::test_support::selected_attention::selected_ids(
                &pos,
                blocks,
                ratio,
                k,
                1 << 20,
            ),
            pos,
        };
        for lanes in [32, 96] {
            assert_matches_reference(
                &format!("ratio {ratio} on {lanes} lanes"),
                &case,
                lanes,
                None,
            );
        }
    }
}

/// A head wider than the 32 lanes of a cluster gives each lane a run of channels (64 channels, two per lane),
/// and the end combine of several clusters reads every cluster's runs: the output equals the reference at 32,
/// 64 and 128 lanes (one, two and four clusters) and under a split. Mutation: the value run reads the key's
/// channel offset (`j * e_k`, with `e_k` the key run) instead of `j * e_v`; with `dk != dv` elsewhere that is
/// the row-6 mutation, and here a combine that publishes runs at the wrong slab offset goes red.
#[test]
fn a_wide_head_equals_the_reference() {
    let (ratio, blocks, k) = (4, 6, 3);
    let lk = ratio * blocks;
    let pos: Vec<i32> = vec![3, 9, 14, 20, 23, 7, 17];
    let case = Case {
        label: "d 64".into(),
        batch: 1,
        hq: 4,
        n_rep: 2,
        lq: pos.len(),
        lk,
        d: 64,
        ratio,
        k,
        ids: poot_graph_ir::test_support::selected_attention::selected_ids(
            &pos,
            blocks,
            ratio,
            k,
            1 << 20,
        ),
        pos,
    };
    for lanes in [32, 64, 128] {
        assert_matches_reference(&format!("d 64 on {lanes} lanes"), &case, lanes, None);
    }
    assert_matches_reference("d 64 split", &case, 64, Some(3));
}

/// The group of heads a workgroup serves is any size, and the head any width the clusters tile: head widths 64, 96, 128
/// and 256 (a lane's run of 2, 3, 4 and 8 channels across a full cluster of 32) against group sizes 1, 2, 6, 7 and 8,
/// streaming and split, each equal to the reference. Mutation: serve `n_rep - 1` heads of the group (the last head's
/// registers never filled); the last head of every group goes red.
#[test]
fn the_walk_serves_every_group_size_and_head_width() {
    let (ratio, blocks, k) = (4, 6, 3);
    let lk = ratio * blocks;
    let pos: Vec<i32> = vec![3, 9, 14, 20, 23];
    for d in [64, 96, 128, 256] {
        for n_rep in [1, 2, 6, 7, 8] {
            let case = Case {
                label: format!("d {d}, {n_rep} heads per group"),
                batch: 1,
                hq: 2 * n_rep,
                n_rep,
                lq: pos.len(),
                lk,
                d,
                ratio,
                k,
                ids: poot_graph_ir::test_support::selected_attention::selected_ids(
                    &pos,
                    blocks,
                    ratio,
                    k,
                    1 << 20,
                ),
                pos: pos.clone(),
            };
            assert_matches_reference(&case.label, &case, 64, None);
            assert_matches_reference(&format!("{} split", case.label), &case, 64, Some(3));
        }
    }
}

/// The stored key extent past the last block (a cache padded off the channel period stores one position
/// more) and an `ids` entry past the cache are never read: the output equals the one over the real keys.
#[test]
fn a_padded_cache_and_a_stray_id_read_no_key_past_the_stored_extent() {
    let (ratio, blocks) = (4, 4);
    let case = Case {
        label: "stray id".into(),
        batch: 1,
        hq: 2,
        n_rep: 1,
        lq: 1,
        lk: ratio * blocks + 1,
        d: 4,
        ratio,
        k: 3,
        // block 99 does not exist: its positions are past the stored keys
        ids: vec![0, 2, 99],
        pos: vec![ratio as i32 * blocks as i32 - 1],
    };
    assert_matches_reference("stray id", &case, 32, None);
}

/// An `ids` entry naming a block the query has not reached (its positions are after the query) reads no key
/// after the query: the kernel is causal on its own, whatever the selection holds. Mutation: drop the causal
/// bound in `block_candidate`.
#[test]
fn an_id_naming_a_future_block_reads_no_key_after_the_query() {
    let case = Case {
        label: "future block".into(),
        batch: 1,
        hq: 2,
        n_rep: 1,
        lq: 1,
        lk: 20,
        d: 4,
        ratio: 4,
        k: 3,
        // position 9: blocks 0 and 1 are complete, block 2 is the unfinished one; block 3 is in the future
        ids: vec![0, 3, 4],
        pos: vec![9],
    };
    assert_matches_reference("future block", &case, 32, None);
}

/// The generated body lowers to a real SPIR-V module that `spirv-val` accepts and to PTX through `llc`
/// (skipped when the tools are absent, as `llc.rs` does): a construct a backend cannot lower fails here with
/// the compiler's own message before any device is opened.
#[test]
fn the_kernel_lowers_to_spirv_and_ptx() {
    use poot_codegen::{CodegenTarget, compile};
    if std::process::Command::new("llc")
        .arg("--version")
        .output()
        .is_err()
    {
        poot_test_util::skip_report("poot-kernelgen", &"llc not on PATH");
        return;
    }
    let dir = std::env::temp_dir().join("poot-selected-attention-lowering");
    std::fs::create_dir_all(&dir).unwrap();
    let spec = kg::AttentionSpec {
        kv: poot_kernelgen::KvLane::F32,
        batch: 1,
        hq: 4,
        n_rep: 2,
        lq: 2,
        lk: 64,
        dk: 32,
        dv: 32,
        key: poot_graph_ir::KeyLayout::Single,
        score: kg::ScoreTransform::Scale {
            scale_bits: 0.25f32.to_bits(),
        },
        mask: kg::MaskKind::Blocks { ratio: 4, k: 8 },
        bound: kg::KeyBound::Static,
        sink: kg::AttentionSink::Absent,
        schedule: kg::AttentionSchedule::Streaming {
            lanes: 64,
            walk: walk_for(32),
        },
        precision: poot_graph_ir::OperandPrecision::Exact,
    };
    let generated = generate_request(&spec);
    for target in [CodegenTarget::SpirvVulkan, CodegenTarget::Nvptx] {
        let out = poot_codegen::artifact_path(&dir, "selected_attention", target);
        compile(&generated.body, target, &out).unwrap_or_else(|e| panic!("{target:?}: {e}"));
        assert!(
            std::fs::metadata(&out).unwrap().len() > 0,
            "{target:?}: empty artifact"
        );
        if target == CodegenTarget::SpirvVulkan
            && std::process::Command::new("spirv-val")
                .arg("--version")
                .output()
                .is_ok()
        {
            let verdict = std::process::Command::new("spirv-val")
                .args(["--relax-block-layout", "--target-env", "vulkan1.2"])
                .arg(&out)
                .output()
                .unwrap();
            assert!(
                verdict.status.success(),
                "spirv-val rejects the module {}: {}",
                out.display(),
                String::from_utf8_lossy(&verdict.stderr)
            );
        }
    }
}

/// POOT-1353: a block-selected fragment attention checks every layout precondition with a typed `KernelGenError`
/// (`br == 1`, no scalar tiled schedule on a block selection, `k_chunk` and `v_chunk` bounds and divisibility,
/// operand-precision agreement) and generates verified Kernel-IR across `Declared(LaneMap::Rdna3)` and `Opaque`
/// fragment layouts, `F16` and `Bf16`, `QOperand::Staged` and `QOperand::Held`, padded GQA head counts (`n_rep = 6,
/// 12, 20`) and chunked `(k_chunk, v_chunk)` stagings.
#[test]
fn the_fragment_selected_attention_validates_preconditions_and_verifies_ir() {
    use poot_target::{FragmentDtype, FragmentLayout, LaneMap};
    let make_spec = |br: usize,
                     bc: usize,
                     lanes: usize,
                     n_rep: usize,
                     d: usize,
                     (dtype, layout, q_op): (FragmentDtype, FragmentLayout, kg::QOperand),
                     (k_chunk, v_chunk): (usize, usize)| {
        let waves = lanes / 32;
        let tile_rows = (br * n_rep).next_multiple_of(16);
        let waves_m = (tile_rows / 16).min(waves).max(1);
        let waves_n = (waves / waves_m).max(1);
        kg::AttentionSpec {
            kv: kg::KvLane::F16,
            batch: 1,
            hq: 2 * n_rep,
            n_rep,
            lq: 128,
            lk: 1024,
            dk: d,
            dv: d,
            key: poot_graph_ir::KeyLayout::Single,
            score: kg::ScoreTransform::Scale {
                scale_bits: (1.0 / (d as f32).sqrt()).to_bits(),
            },
            mask: kg::MaskKind::Blocks { ratio: 4, k: 32 },
            bound: kg::KeyBound::Static,
            sink: kg::AttentionSink::Absent,
            schedule: kg::AttentionSchedule::Tiled {
                br,
                bc,
                lanes,
                micro: kg::AttentionMicro::Fragment {
                    dtype,
                    layout,
                    score: kg::WaveTile {
                        waves_m,
                        waves_n,
                        rows: (tile_rows / (16 * waves_m)).max(1) as u32,
                        cols: (bc / (16 * waves_n)).max(1) as u32,
                    },
                    out: kg::WaveTile {
                        waves_m,
                        waves_n,
                        rows: (tile_rows / (16 * waves_m)).max(1) as u32,
                        cols: (d / (16 * waves_n)).max(1) as u32,
                    },
                    q: q_op,
                    k_chunk,
                    v_chunk,
                    pipeline: kg::StagePipeline::Single,
                },
            },
            precision: poot_graph_ir::OperandPrecision::Narrow(dtype),
        }
    };

    let declared = FragmentLayout::Declared(LaneMap::Rdna3);
    let opaque = FragmentLayout::Opaque;
    let try_gen = |spec: &kg::AttentionSpec| {
        kg::generate(
            &kg::KernelRequest::Attention(spec.clone()),
            &poot_test_util::device_caps::vulkan_rdna3_igpu(),
            &limits(),
        )
    };

    // Typed refusals on precondition violations.
    let br_two = make_spec(
        2,
        64,
        128,
        12,
        64,
        (FragmentDtype::F16, opaque, kg::QOperand::Staged),
        (64, 64),
    );
    assert!(matches!(
        try_gen(&br_two),
        Err(kg::KernelGenError::Unsupported { .. })
    ));

    let mut scalar_blocks = make_spec(
        1,
        64,
        128,
        16,
        64,
        (FragmentDtype::F16, opaque, kg::QOperand::Staged),
        (64, 64),
    );
    scalar_blocks.precision = poot_graph_ir::OperandPrecision::Exact;
    scalar_blocks.schedule = kg::AttentionSchedule::Tiled {
        br: 1,
        bc: 64,
        lanes: 128,
        micro: kg::AttentionMicro::Scalar {
            score: kg::LaneTile { rows: 2, cols: 4 },
            out: kg::LaneTile { rows: 2, cols: 4 },
        },
    };
    assert!(matches!(
        try_gen(&scalar_blocks),
        Err(kg::KernelGenError::Unsupported { .. })
    ));

    assert!(matches!(
        try_gen(&make_spec(
            1,
            64,
            128,
            12,
            64,
            (FragmentDtype::F16, opaque, kg::QOperand::Staged),
            (0, 64),
        )),
        Err(kg::KernelGenError::BelowMinimum { .. })
    ));
    assert!(matches!(
        try_gen(&make_spec(
            1,
            64,
            128,
            12,
            64,
            (FragmentDtype::F16, opaque, kg::QOperand::Staged),
            (128, 64),
        )),
        Err(kg::KernelGenError::ExceedsBound { .. })
    ));
    assert!(matches!(
        try_gen(&make_spec(
            1,
            64,
            128,
            12,
            64,
            (FragmentDtype::F16, opaque, kg::QOperand::Staged),
            (48, 64),
        )),
        Err(kg::KernelGenError::NotDivisible { .. })
    ));
    assert!(matches!(
        try_gen(&make_spec(
            1,
            64,
            128,
            12,
            64,
            (FragmentDtype::F16, opaque, kg::QOperand::Staged),
            (64, 48),
        )),
        Err(kg::KernelGenError::NotDivisible { .. })
    ));

    // Verified IR across layouts, dtypes, QOperand, AttentionSink, padded group sizes and chunking.
    for (n_rep, d, chunks, q_op, sink) in [
        (
            6,
            64,
            (64, 64),
            kg::QOperand::Held,
            kg::AttentionSink::Absent,
        ),
        (
            12,
            64,
            (32, 16),
            kg::QOperand::Staged,
            kg::AttentionSink::PerHead(kg::KvLane::F32),
        ),
        (
            12,
            256,
            (128, 16),
            kg::QOperand::Staged,
            kg::AttentionSink::Absent,
        ),
        (
            16,
            256,
            (256, 64),
            kg::QOperand::Staged,
            kg::AttentionSink::Absent,
        ),
        (
            20,
            128,
            (64, 32),
            kg::QOperand::Staged,
            kg::AttentionSink::Absent,
        ),
    ] {
        for dtype in [FragmentDtype::F16, FragmentDtype::Bf16] {
            for layout in [declared, opaque] {
                let mut spec = make_spec(1, 64, 128, n_rep, d, (dtype, layout, q_op), chunks);
                spec.sink = sink;
                let generated = try_gen(&spec).unwrap_or_else(|e| {
                    panic!("n_rep={n_rep} d={d} chunks={chunks:?} {dtype:?} {layout:?}: {e}")
                });
                generated.body.verify().unwrap_or_else(|e| {
                    panic!(
                        "IR verification failed for n_rep={n_rep} d={d} chunks={chunks:?}: {e:?}"
                    )
                });
            }
        }
    }

    // Verify fragment Blocks IR emits the empty-selection `l > 0.0` zero-output guard (not present on Causal)
    // and bounds raw block indices by `max_blocks = lk.div_ceil(ratio)` before multiplying by `ratio`.
    let has_bin_const = |body: &poot_kernel_ir::Body,
                         want_op: poot_kernel_ir::BinOp,
                         want_const: poot_kernel_ir::Constant| {
        body.blocks.iter().any(|blk| {
            blk.statements.iter().any(|stmt| {
                matches!(
                    stmt,
                    poot_kernel_ir::Statement::Assign(
                        _,
                        poot_kernel_ir::Rvalue::BinaryOp(op, _, poot_kernel_ir::Operand::Const(c))
                    ) if *op == want_op && *c == want_const
                )
            })
        })
    };
    let blocks_spec = make_spec(
        1,
        64,
        128,
        12,
        64,
        (FragmentDtype::F16, opaque, kg::QOperand::Staged),
        (64, 64),
    );
    let mut causal_spec = blocks_spec.clone();
    causal_spec.mask = kg::MaskKind::Causal { window: None };
    let blocks_gen = try_gen(&blocks_spec).expect("blocks fragment");
    let causal_gen = try_gen(&causal_spec).expect("causal fragment");
    assert!(
        has_bin_const(
            &blocks_gen.body,
            poot_kernel_ir::BinOp::Gt,
            poot_kernel_ir::Constant::F32(0.0),
        ),
        "MaskKind::Blocks fragment body must emit `l > 0.0` zero-mass epilogue guard"
    );
    assert!(
        !has_bin_const(
            &causal_gen.body,
            poot_kernel_ir::BinOp::Gt,
            poot_kernel_ir::Constant::F32(0.0),
        ),
        "non-selected MaskKind::Causal body should not gain zero-mass epilogue branch"
    );
    assert!(
        has_bin_const(
            &blocks_gen.body,
            poot_kernel_ir::BinOp::Lt,
            poot_kernel_ir::Constant::Usize(blocks_spec.lk.div_ceil(4) as u64),
        ),
        "MaskKind::Blocks fragment body must bound block index by lk.div_ceil(ratio) before multiplication"
    );

    // `poot_kernel_ir::interp::run` executes layout-independent `WmmaLoadLds`/`WmmaStoreLds`, so the Opaque
    // fragment selected-attention body runs end-to-end on the reference interpreter: with uniform `V = 1.0`,
    // the softmax-weighted average over selected block 0 equals `1.0` at every output coordinate.
    let mut tiny_spec = make_spec(
        1,
        64,
        128,
        12,
        64,
        (FragmentDtype::F16, opaque, kg::QOperand::Staged),
        (64, 64),
    );
    tiny_spec.hq = 12;
    tiny_spec.lq = 1;
    tiny_spec.lk = 8;
    tiny_spec.mask = kg::MaskKind::Blocks { ratio: 4, k: 2 };
    let tiny = try_gen(&tiny_spec).expect("tiny fragment");
    let mut tiny_bufs = vec![
        Buffer::from_f32s(&vec![0.1; 12 * 64]),
        Buffer::from_halves(poot_kernel_ir::Ty::F16, &vec![1.0; 8 * 64]),
        Buffer::from_halves(poot_kernel_ir::Ty::F16, &vec![1.0; 8 * 64]),
        Buffer::from_i32s(&[0, -1]),
        Buffer::from_i32s(&[3]),
        Buffer::from_f32s(&vec![0.0; 12 * 64]),
    ];
    run(&tiny.body, [1, 1, 1], &mut tiny_bufs).expect("tiny Opaque fragment executes in interp");
    let out = tiny_bufs[5].to_f32s().expect("f32 output");
    for (i, &v) in out.iter().enumerate() {
        assert!(
            (v - 1.0).abs() <= 1e-5,
            "tiny fragment output[{i}] = {v}, expected 1.0"
        );
    }
}

/// POOT-1353: the Flash-Next fragment selected-attention body (`hq = 24, n_rep = 12, dk = 256, dv = 256, ratio = 4,
/// k = 512, br = 1, bc = 64, lanes = 128, k_chunk = 128, v_chunk = 16, Opaque, F16`) lowers to NVPTX emitting
/// `wmma.mma.sync.aligned` within NVIDIA's 48 KiB static `.shared` ceiling (`<= 49_152` bytes), and lowers to
/// Vulkan SPIR-V (`OpCooperativeMatrixMulAddKHR`) accepted by `spirv-val`.
#[test]
fn the_fragment_selected_attention_lowers_to_wmma_ptx_and_coopmat_spirv() {
    use poot_codegen::{CodegenTarget, compile};
    if std::process::Command::new("llc")
        .arg("--version")
        .output()
        .is_err()
    {
        poot_test_util::skip_report("poot-kernelgen", &"llc not on PATH");
        return;
    }
    let dir = std::env::temp_dir().join("poot-fragment-selected-attention-lowering");
    std::fs::create_dir_all(&dir).unwrap();
    let spec = kg::AttentionSpec {
        kv: kg::KvLane::F16,
        batch: 1,
        hq: 24,
        n_rep: 12,
        lq: 1024,
        lk: 32_768,
        dk: 256,
        dv: 256,
        key: poot_graph_ir::KeyLayout::Single,
        score: kg::ScoreTransform::Scale {
            scale_bits: 0.0625f32.to_bits(),
        },
        mask: kg::MaskKind::Blocks { ratio: 4, k: 512 },
        bound: kg::KeyBound::Static,
        sink: kg::AttentionSink::Absent,
        schedule: kg::AttentionSchedule::Tiled {
            br: 1,
            bc: 64,
            lanes: 128,
            micro: kg::AttentionMicro::Fragment {
                dtype: poot_target::FragmentDtype::F16,
                layout: poot_target::FragmentLayout::Opaque,
                score: kg::WaveTile {
                    waves_m: 1,
                    waves_n: 4,
                    rows: 1,
                    cols: 1,
                },
                out: kg::WaveTile {
                    waves_m: 1,
                    waves_n: 4,
                    rows: 1,
                    cols: 4,
                },
                q: kg::QOperand::Staged,
                k_chunk: 128,
                v_chunk: 16,
                pipeline: kg::StagePipeline::Single,
            },
        },
        precision: poot_graph_ir::OperandPrecision::Narrow(poot_target::FragmentDtype::F16),
    };
    assert_eq!(
        spec.tiled_lds_bytes().unwrap().unwrap(),
        49_152,
        "48 KiB static shared memory budget on NVIDIA"
    );
    let mut ptx_caps = poot_target::DeviceCaps::ptx_default();
    ptx_caps.matrix_units = poot_target::Queried::Known(poot_target::MatrixUnits::nvidia((8, 9)));
    let generated = kg::generate(&kg::KernelRequest::Attention(spec), &ptx_caps, &limits())
        .expect("the Flash-Next fragment selected attention generates");

    let ptx_out =
        poot_codegen::artifact_path(&dir, "fragment_selected_attention", CodegenTarget::Nvptx);
    compile(&generated.body, CodegenTarget::Nvptx, &ptx_out)
        .unwrap_or_else(|e| panic!("Nvptx: {e}"));
    let ptx = std::fs::read_to_string(&ptx_out).unwrap();
    assert!(
        ptx.contains("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"),
        "expected tensor-core mma.sync.aligned.m16n8k16 in PTX"
    );
    assert!(
        ptx.contains("ldmatrix.sync.aligned.m8n8.x4.shared.b16"),
        "expected ldmatrix.sync.aligned.m8n8.x4.shared.b16 in PTX"
    );
    assert!(
        !ptx.contains("wmma."),
        "expected zero legacy wmma.* instructions in PTX"
    );
    let shared_bytes: usize = ptx
        .lines()
        .filter_map(|line| {
            let trimmed = line.trim();
            if !trimmed.starts_with(".shared") {
                return None;
            }
            let elem_bytes = if trimmed.contains(".b8 ") || trimmed.contains(".u8 ") {
                1usize
            } else if trimmed.contains(".b16 ")
                || trimmed.contains(".u16 ")
                || trimmed.contains(".f16 ")
            {
                2
            } else if trimmed.contains(".b32 ")
                || trimmed.contains(".u32 ")
                || trimmed.contains(".f32 ")
            {
                4
            } else if trimmed.contains(".b64 ") || trimmed.contains(".u64 ") {
                8
            } else {
                return None;
            };
            let count: usize = trimmed.split('[').nth(1)?.split(']').next()?.parse().ok()?;
            Some(elem_bytes * count)
        })
        .sum();
    assert_eq!(
        shared_bytes, 49_152,
        "PTX .shared declarations must total 48 KiB (49152 bytes)"
    );

    let spirv_out = poot_codegen::artifact_path(
        &dir,
        "fragment_selected_attention",
        CodegenTarget::SpirvVulkan,
    );
    compile(&generated.body, CodegenTarget::SpirvVulkan, &spirv_out)
        .unwrap_or_else(|e| panic!("SpirvVulkan: {e}"));
    if std::process::Command::new("spirv-val")
        .arg("--version")
        .output()
        .is_ok()
    {
        let verdict = std::process::Command::new("spirv-val")
            .args(["--relax-block-layout", "--target-env", "vulkan1.2"])
            .arg(&spirv_out)
            .output()
            .unwrap();
        assert!(
            verdict.status.success(),
            "spirv-val rejects the module {}: {}",
            spirv_out.display(),
            String::from_utf8_lossy(&verdict.stderr)
        );
    }
}
