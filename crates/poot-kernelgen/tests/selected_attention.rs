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

    // POOT-1796 SC-002: `KeyLayout::Paged { block }` in both `clustered` (`Streaming` and `SplitKv`)
    // and `tiled` (`FragmentLayout::Opaque`, `F16` KV) reads the scattered `[pool_slots, Hkv, D]` pool
    // via `read: [B, nb]` bit-for-bit identically to `KeyLayout::Single`, ignoring poisoned unused blocks.
    {
        let block = 8usize;
        let nb = 4usize;
        let lk = nb * block;
        let paged_case = Case {
            label: "paged_selected_attention_d64".into(),
            batch: 2,
            hq: 4,
            n_rep: 2,
            lq: 3,
            lk,
            d: 64,
            ratio: 8,
            k: 3,
            pos: vec![5, 19, 31, 7, 22, 29],
            ids: vec![
                -1, -1, -1, // b0 q0: tail block 0
                0, 1, -1, // b0 q1: blocks 0, 1 + tail block 2
                0, 2, 3, // b0 q2: blocks 0, 2, 3
                -1, -1, -1, // b1 q0: pos 7 complete block 0 boundary -> empty -> 0.0
                1, 2, -1, // b1 q1: blocks 1, 2
                0, 1, 2, // b1 q2: blocks 0, 1, 2 + tail block 3
            ],
        };
        let [q, k_contig, v_contig] = paged_case.operands(61);
        let hkv = paged_case.hkv();
        let d = paged_case.d;
        let pool_blocks = 9usize;
        let pool_slots = pool_blocks * block;
        let read_table: Vec<i32> = vec![5, 1, 7, 3, 8, 0, 6, 2]; // block 4 unused & poisoned
        let mut k_pool = vec![f32::NAN; pool_slots * hkv * d];
        let mut v_pool = vec![f32::NAN; pool_slots * hkv * d];
        for b in 0..paged_case.batch {
            for blk in 0..nb {
                let phys_blk = read_table[b * nb + blk] as usize;
                for off in 0..block {
                    let pos_idx = blk * block + off;
                    let phys_slot = phys_blk * block + off;
                    for h in 0..hkv {
                        let src = ((b * hkv + h) * lk + pos_idx) * d;
                        let dst = (phys_slot * hkv + h) * d;
                        k_pool[dst..dst + d].copy_from_slice(&k_contig[src..src + d]);
                        v_pool[dst..dst + d].copy_from_slice(&v_contig[src..src + d]);
                    }
                }
            }
        }
        let out_len = paged_case.batch * paged_case.hq * paged_case.lq * d;
        for splits in [None, Some(3usize)] {
            let mut case_for_run = paged_case.clone();
            if splits.is_some() {
                // Under SplitKv, every causal query has at least its own position selected.
                case_for_run.ids[9] = 0;
            }
            let single_out = interpret(&case_for_run, 64, splits, &q, &k_contig, &v_contig);
            let paged_spec = kg::AttentionSpec {
                kv: kg::KvLane::F32,
                batch: case_for_run.batch,
                hq: case_for_run.hq,
                n_rep: case_for_run.n_rep,
                lq: case_for_run.lq,
                lk,
                dk: d,
                dv: d,
                key: poot_graph_ir::KeyLayout::Paged {
                    block: NonZeroUsize::new(block).unwrap(),
                },
                score: kg::ScoreTransform::Scale {
                    scale_bits: (1.0 / (d as f32).sqrt()).to_bits(),
                },
                mask: kg::MaskKind::Blocks {
                    ratio: case_for_run.ratio,
                    k: case_for_run.k,
                },
                bound: kg::KeyBound::Static,
                sink: kg::AttentionSink::Absent,
                schedule: match splits {
                    None => kg::AttentionSchedule::Streaming {
                        lanes: 64,
                        walk: walk_for(d),
                    },
                    Some(s) => kg::AttentionSchedule::SplitKv {
                        lanes: 64,
                        splits: s,
                        min_units: 1,
                        walk: walk_for(d),
                    },
                },
                precision: poot_graph_ir::OperandPrecision::Exact,
            };
            let generated = generate_request(&paged_spec);
            let groups = [
                generated.launch.grid[0] / 64,
                generated.launch.grid[1],
                generated.launch.grid[2],
            ];
            let paged_out = match splits {
                None => {
                    let mut bufs = vec![
                        Buffer::from_f32s(&q),
                        Buffer::from_f32s(&k_pool),
                        Buffer::from_f32s(&v_pool),
                        Buffer::from_i32s(&case_for_run.ids),
                        Buffer::from_i32s(&case_for_run.pos),
                        Buffer::from_i32s(&read_table),
                        Buffer::from_f32s(&vec![f32::NAN; out_len]),
                    ];
                    run(&generated.body, groups, &mut bufs).unwrap();
                    bufs[6].to_f32s().unwrap()
                }
                Some(_) => {
                    let mut bufs = vec![
                        Buffer::from_f32s(&q),
                        Buffer::from_f32s(&k_pool),
                        Buffer::from_f32s(&v_pool),
                        Buffer::from_i32s(&case_for_run.ids),
                        Buffer::from_i32s(&case_for_run.pos),
                        Buffer::from_i32s(&read_table),
                        Buffer::from_f32s(&vec![f32::NAN; paged_spec.partial_elems().unwrap()]),
                    ];
                    run(&generated.body, groups, &mut bufs).unwrap();
                    let combine_spec = kg::AttentionCombineSpec::of(&paged_spec).unwrap();
                    let combine = kg::generate(
                        &kg::KernelRequest::AttentionCombine(combine_spec),
                        &poot_test_util::device_caps::wgpu_rdna3_igpu(),
                        &limits(),
                    )
                    .unwrap();
                    let cgroups = [
                        combine.launch.grid[0] / 64,
                        combine.launch.grid[1],
                        combine.launch.grid[2],
                    ];
                    let mut cbufs = vec![
                        std::mem::replace(&mut bufs[6], Buffer::from_f32s(&[])),
                        Buffer::from_f32s(&vec![f32::NAN; out_len]),
                    ];
                    run(&combine.body, cgroups, &mut cbufs).unwrap();
                    cbufs[1].to_f32s().unwrap()
                }
            };
            for (i, (&g, &w)) in paged_out.iter().zip(&single_out).enumerate() {
                assert!(g.is_finite(), "paged splits={splits:?} elem {i} is NaN");
                assert_eq!(
                    g.to_bits(),
                    w.to_bits(),
                    "paged splits={splits:?} elem {i}: got {g}, single {w}"
                );
            }
        }
    }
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

    // POOT-1788 SC-001: n_rep = 8, dv = 256, lanes = 128, cluster = 32 (clusters = 4) batches post-walk head
    // merges within <= 16,384 B of LDS (8,448 B at head_batch = 2, eliminating the 33,024 B > 32 KiB overrun)
    // and matches the f64 reference for both Streaming and SplitKv.
    let sc001_case = Case {
        label: "sc001_clustered_d256_nrep8_l128".into(),
        batch: 1,
        hq: 16,
        n_rep: 8,
        lq: pos.len(),
        lk,
        d: 256,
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
    for splits in [None, Some(3usize)] {
        let spec = kg::AttentionSpec {
            kv: kg::KvLane::F32,
            batch: sc001_case.batch,
            hq: sc001_case.hq,
            n_rep: sc001_case.n_rep,
            lq: sc001_case.lq,
            lk: sc001_case.lk,
            dk: 256,
            dv: 256,
            key: poot_graph_ir::KeyLayout::Single,
            score: kg::ScoreTransform::Scale {
                scale_bits: (1.0 / 16.0f32).to_bits(),
            },
            mask: kg::MaskKind::Blocks { ratio, k },
            bound: kg::KeyBound::Static,
            sink: kg::AttentionSink::Absent,
            schedule: match splits {
                None => kg::AttentionSchedule::Streaming {
                    lanes: 128,
                    walk: walk_for(256),
                },
                Some(splits) => kg::AttentionSchedule::SplitKv {
                    lanes: 128,
                    splits,
                    min_units: 1,
                    walk: walk_for(256),
                },
            },
            precision: poot_graph_ir::OperandPrecision::Exact,
        };
        let lds = spec.clustered_lds_bytes().expect("clustered LDS");
        assert!(
            lds <= 16_384,
            "SC-001: expected clustered LDS <= 16,384 B, got {lds}"
        );
        assert_eq!(lds, 8_448);
        assert_eq!(spec.clustered_head_batch(), Some(2));
        let generated = generate_request(&spec);
        let measured = kg::BodyUse::measure(&generated.body).expect("measure clustered LDS");
        assert_eq!(measured.lds_bytes, lds as u64);
        assert_matches_reference(
            &format!("{} splits={splits:?}", sc001_case.label),
            &sc001_case,
            128,
            splits,
        );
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

    // Typed refusals on precondition violations (FR-005).
    let br_zero = make_spec(
        0,
        64,
        128,
        8,
        64,
        (FragmentDtype::F16, opaque, kg::QOperand::Staged),
        (64, 64),
    );
    assert!(
        matches!(
            br_zero.tiled_lds_bytes(),
            Some(Err(kg::KernelGenError::Unsupported { .. }))
        ),
        "br=0 must be refused as Unsupported by TiledLayout::of"
    );
    for bad_br in [3usize, 32] {
        let bad = make_spec(
            bad_br,
            64,
            128,
            8,
            64,
            (FragmentDtype::F16, opaque, kg::QOperand::Staged),
            (64, 64),
        );
        assert!(
            matches!(try_gen(&bad), Err(kg::KernelGenError::Unsupported { .. })),
            "br={bad_br} must be refused as Unsupported"
        );
    }

    let mut async_br2 = make_spec(
        2,
        64,
        128,
        8,
        64,
        (FragmentDtype::F16, declared, kg::QOperand::Staged),
        (64, 64),
    );
    if let kg::AttentionSchedule::Tiled {
        micro: kg::AttentionMicro::Fragment { pipeline, .. },
        ..
    } = &mut async_br2.schedule
    {
        *pipeline = kg::StagePipeline::DoubleAsync;
    }
    assert!(
        matches!(
            try_gen(&async_br2),
            Err(kg::KernelGenError::Unsupported { .. })
        ),
        "DoubleAsync with br > 1 must be refused as Unsupported"
    );

    // Valid multi-query br = 2 (n_rep = 8, d = 256, bc = 32, lanes = 64) verifies IR on both Declared and
    // Opaque: Declared(Rdna3) shrinks RED_ARRAY 16x via in-wave SubgroupShuffleXor (30,848 B), while Opaque
    // aliases spill scratch onto KV_ARRAY (32,768 B, 10 locals, 0 dedicated scratch).
    for (layout, expected_lds) in [(declared, 30_848usize), (opaque, 32_768usize)] {
        let qwen4 = make_spec(
            2,
            32,
            64,
            8,
            256,
            (FragmentDtype::F16, layout, kg::QOperand::Staged),
            (256, 32),
        );
        assert_eq!(qwen4.tiled_lds_bytes().unwrap().unwrap(), expected_lds);
        let generated = try_gen(&qwen4).expect("br=2 Qwen4 QSA generates");
        generated.body.verify().expect("br=2 Qwen4 QSA verifies");
        assert_eq!(generated.body.workgroup_locals.len(), 10);
        assert_eq!(
            generated.body.workgroup_locals[0].elem_ty,
            poot_kernel_ir::Ty::U32
        );
    }

    // POOT-1788 SC-002: StagePipeline::Single SelectedAttention with warp_row_softmax == true (Declared
    // layout with waves_n == 1) declares zero softmax LDS arrays (only [KV, P, (Q), cand, cand_mask]).
    for (br, bc, lanes, q_op, expected_locals) in [
        (2usize, 32usize, 32usize, kg::QOperand::Staged, 5usize),
        (2, 32, 32, kg::QOperand::Held, 4),
        (4, 32, 64, kg::QOperand::Staged, 5),
        (4, 16, 64, kg::QOperand::Held, 4),
    ] {
        let wrs = make_spec(
            br,
            bc,
            lanes,
            8,
            64,
            (FragmentDtype::F16, declared, q_op),
            (64, bc),
        );
        let generated = try_gen(&wrs).expect("warp_row_softmax SelectedAttention generates");
        generated
            .body
            .verify()
            .expect("warp_row_softmax SelectedAttention verifies");
        assert_eq!(
            generated.body.workgroup_locals.len(),
            expected_locals,
            "warp_row_softmax br={br} bc={bc} lanes={lanes} {q_op:?} must omit all 5 softmax LDS arrays: {:?}",
            generated.body.workgroup_locals
        );
    }

    // POOT-1788 SC-002: RDNA3.5 128-lane bc = 64 (64, 16) Qwen4 QSA schedule stays at 24,064 B <= 32 KiB.
    let qwen4_128 = make_spec(
        2,
        64,
        128,
        8,
        256,
        (FragmentDtype::F16, declared, kg::QOperand::Staged),
        (64, 16),
    );
    assert_eq!(qwen4_128.tiled_lds_bytes().unwrap().unwrap(), 24_064);
    let qwen4_128_gen = try_gen(&qwen4_128).expect("br=2 bc=64 l=128 Qwen4 QSA generates");
    qwen4_128_gen
        .body
        .verify()
        .expect("br=2 bc=64 l=128 Qwen4 QSA verifies");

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
        32_768,
        "Opaque spill scratch aliases onto KV_ARRAY (-16384 B -> 32768 B <= 48 KiB)"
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
        shared_bytes, 32_768,
        "PTX .shared declarations with aliased KV scratch must total 32768 bytes"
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
            .args(["--relax-block-layout", "--target-env", "vulkan1.3"])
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

    // POOT-1774 SC-002: br = 2, n_rep = 8, bc = 32, lanes = 64, dk = dv = 256, Opaque (aliased scratch)
    // lowers to valid Vulkan 1.3 SPIR-V accepted by spirv-val.
    let br2_spec = kg::AttentionSpec {
        kv: kg::KvLane::F16,
        batch: 1,
        hq: 16,
        n_rep: 8,
        lq: 1024,
        lk: 8196,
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
            br: 2,
            bc: 32,
            lanes: 64,
            micro: kg::AttentionMicro::Fragment {
                dtype: poot_target::FragmentDtype::F16,
                layout: poot_target::FragmentLayout::Opaque,
                score: kg::WaveTile {
                    waves_m: 1,
                    waves_n: 2,
                    rows: 1,
                    cols: 1,
                },
                out: kg::WaveTile {
                    waves_m: 1,
                    waves_n: 2,
                    rows: 1,
                    cols: 8,
                },
                q: kg::QOperand::Staged,
                k_chunk: 256,
                v_chunk: 32,
                pipeline: kg::StagePipeline::Single,
            },
        },
        precision: poot_graph_ir::OperandPrecision::Narrow(poot_target::FragmentDtype::F16),
    };
    assert_eq!(br2_spec.tiled_lds_bytes().unwrap().unwrap(), 32_768);
    let br2_gen = kg::generate(
        &kg::KernelRequest::Attention(br2_spec),
        &poot_test_util::device_caps::vulkan_rdna3_igpu(),
        &limits(),
    )
    .expect("br=2 Opaque selected attention generates");
    let br2_spv = poot_codegen::artifact_path(
        &dir,
        "fragment_selected_attention_br2",
        CodegenTarget::SpirvVulkan,
    );
    compile(&br2_gen.body, CodegenTarget::SpirvVulkan, &br2_spv)
        .unwrap_or_else(|e| panic!("SpirvVulkan br2: {e}"));
    if std::process::Command::new("spirv-val")
        .arg("--version")
        .output()
        .is_ok()
    {
        let verdict = std::process::Command::new("spirv-val")
            .args(["--relax-block-layout", "--target-env", "vulkan1.3"])
            .arg(&br2_spv)
            .output()
            .unwrap();
        assert!(
            verdict.status.success(),
            "spirv-val rejects br=2 module {}: {}",
            br2_spv.display(),
            String::from_utf8_lossy(&verdict.stderr)
        );
    }
}

fn fragment_selected_spec(
    case: &Case,
    br: usize,
    bc: usize,
    lanes: usize,
    layout: poot_target::FragmentLayout,
    q_op: kg::QOperand,
    (k_chunk, v_chunk): (usize, usize),
) -> kg::AttentionSpec {
    let waves = lanes / 32;
    let tile_rows = (br * case.n_rep).next_multiple_of(16);
    let waves_m = (tile_rows / 16).min(waves).max(1);
    let waves_n = (waves / waves_m).max(1);
    kg::AttentionSpec {
        kv: kg::KvLane::F16,
        batch: case.batch,
        hq: case.hq,
        n_rep: case.n_rep,
        lq: case.lq,
        lk: case.lk,
        dk: case.d,
        dv: case.d,
        key: poot_graph_ir::KeyLayout::Single,
        score: kg::ScoreTransform::Scale {
            scale_bits: case.scale().to_bits(),
        },
        mask: kg::MaskKind::Blocks {
            ratio: case.ratio,
            k: case.k,
        },
        bound: kg::KeyBound::Static,
        sink: kg::AttentionSink::Absent,
        schedule: kg::AttentionSchedule::Tiled {
            br,
            bc,
            lanes,
            micro: kg::AttentionMicro::Fragment {
                dtype: poot_target::FragmentDtype::F16,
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
                    cols: (case.d / (16 * waves_n)).max(1) as u32,
                },
                q: q_op,
                k_chunk,
                v_chunk,
                pipeline: kg::StagePipeline::Single,
            },
        },
        precision: poot_graph_ir::OperandPrecision::Narrow(poot_target::FragmentDtype::F16),
    }
}

fn round_f16_slice(values: &[f32]) -> Vec<f32> {
    values
        .iter()
        .map(|&v| poot_tensor::float::f16_to_f32(poot_tensor::float::f32_to_f16(v)))
        .collect()
}

fn encode_f16_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 2);
    for &v in values {
        out.extend_from_slice(&poot_tensor::float::f32_to_f16(v).to_le_bytes());
    }
    out
}

fn encode_f32_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn encode_i32_bytes(values: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn decode_f32_bytes(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

/// Comprehensive POOT-1774 SC-002 fixture matrix: overlapping, partially overlapping, 100% disjoint,
/// empty-query paired with non-empty sibling, shared unfinished tail at differing positions, complete-block
/// boundary vs unfinished tail, stray/future/wraparound IDs, padded `lk`, `ratio < bc`, `ratio > bc`,
/// non-divisor `ratio`, and odd `lq`.
fn sc002_cases(d: usize) -> Vec<(Case, usize, usize, usize)> {
    // (case, br, bc, lanes)
    let mut out = Vec::new();

    // 1. Overlapping, partial-overlap, 100% disjoint, empty-query + sibling, shared tail, odd lq = 9, ratio = 4 < bc = 32.
    let k = 4;
    let ratio = 4;
    let lk = 33; // padded off ratio: max_blocks = 9, block 8 has only key 32
    let pos = vec![
        9,  // q0: pair 0 (overlapping): blocks 0, 1 + tail block 2 [8, 9]
        10, // q1: pair 0 (overlapping): blocks 0, 1 + tail block 2 [8, 9, 10]
        19, // q2: pair 1 (100% disjoint): blocks 0, 2 + tail none (19+1=20)
        19, // q3: pair 1 (100% disjoint): blocks 1, 3 + tail none
        3,  // q4: pair 2 (empty query): ids = [-1; 4], pos = 3 -> 0 candidates -> exact 0.0
        13, // q5: pair 2 (non-empty sibling + stray/future): block 0, future 6, wrap 1<<30 + tail [12, 13]
        15, // q6: pair 3 (partial overlap + boundary): complete boundary, no tail
        16, // q7: pair 3 (partial overlap + tail): tail [16]
        32, // q8: odd tail query (paired with inactive padded q9): block 0, 7 + tail [32] (keys 33..35 past lk)
    ];
    let ids = vec![
        0,
        1,
        -1,
        -1, // q0
        0,
        1,
        -1,
        -1, // q1
        0,
        2,
        -1,
        -1, // q2 (disjoint from q3)
        1,
        3,
        -1,
        -1, // q3 (disjoint from q2)
        -1,
        -1,
        -1,
        -1, // q4 (truly empty)
        0,
        6,
        1 << 30,
        -1, // q5 (future + wraparound)
        0,
        2,
        3,
        -1, // q6
        1,
        2,
        -1,
        -1, // q7
        0,
        7,
        9,
        -1, // q8 (stray block 9 >= max_blocks)
    ];
    out.push((
        Case {
            label: format!("sc002_br2_ratio4_d{d}"),
            batch: 1,
            hq: 8,
            n_rep: 8,
            lq: pos.len(),
            lk,
            d,
            ratio,
            k,
            pos,
            ids,
        },
        2,
        32,
        64,
    ));

    // 2. ratio > bc (ratio = 48, bc = 32): multi-tile block straddling + disjoint + unfinished tail + odd lq = 3.
    let pos_big = vec![60, 100, 15];
    let ids_big = vec![
        0, -1, // q0: block 0 (0..48) + tail block 1 (48..=60)
        1, -1, // q1: block 1 (48..96) + tail block 2 (96..=100), disjoint from q0's block 0
        -1, -1, // q2: odd query, tail block 0 (0..=15)
    ];
    out.push((
        Case {
            label: format!("sc002_br2_ratio48_gt_bc32_d{d}"),
            batch: 1,
            hq: 8,
            n_rep: 8,
            lq: pos_big.len(),
            lk: 105,
            d,
            ratio: 48,
            k: 2,
            pos: pos_big,
            ids: ids_big,
        },
        2,
        32,
        64,
    ));

    // 3. Non-divisor ratio = 6, bc = 32, br = 4, n_rep = 4, odd lq = 5 (tests br = 4 and block straddling tile edge).
    if d == 64 {
        let pos_r6 = vec![23, 25, 29, 5, 19];
        let ids_r6 = vec![
            0, 2, -1, // q0
            1, 2, -1, // q1
            0, 3, -1, // q2
            -1, -1, -1, // q3: pos=5 -> complete boundary, empty!
            1, -1, -1, // q4: odd query
        ];
        out.push((
            Case {
                label: "sc002_br4_ratio6_d64".into(),
                batch: 1,
                hq: 4,
                n_rep: 4,
                lq: pos_r6.len(),
                lk: 32,
                d: 64,
                ratio: 6,
                k: 3,
                pos: pos_r6,
                ids: ids_r6,
            },
            4,
            32,
            64,
        ));
    }

    out
}

fn check_sc002_output(
    label: &str,
    case: &Case,
    got: &[f32],
    want: &[f64],
    br1: Option<&[f32]>,
    empty_q: Option<usize>,
) {
    assert_eq!(got.len(), want.len(), "{label}: output length");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let q_idx = (i / case.d) % case.lq;
        if empty_q == Some(q_idx) {
            assert_eq!(g, 0.0, "{label}: empty query q{q_idx} elem {i} != 0.0");
            continue;
        }
        assert!(
            g.is_finite() && (f64::from(g) - w).abs() <= 2.5e-3 * (1.0 + w.abs()),
            "{label}: elem {i} (q={q_idx}, ch={}): got {g}, ref {w}",
            i % case.d
        );
        if let Some(br1_out) = br1 {
            let b1 = br1_out[i];
            assert!(
                (g - b1).abs() <= 2.5e-3 * (1.0 + b1.abs()),
                "{label}: br>1 vs br=1 elem {i} (q={q_idx}): got {g}, br1 {b1}"
            );
        }
    }
}

/// POOT-1774 SC-002 on `poot-kernel-ir::interp`: verifies Opaque scratch aliasing onto `KV_ARRAY`
/// (`ColRuns` for `lanes < dv`, both `Staged` and `Held` Q, unchunked and chunked) and `br > 1` sorted-block
/// union parity against both the independent f64 reference and `br == 1`.
/// Mutation: ignore `cand_mask_array` in `emit_hide_unseen`; the disjoint pair (q2/q3) goes red.
#[test]
fn the_fragment_selected_attention_br_gt_1_matches_reference_in_interp() {
    let caps = poot_test_util::device_caps::vulkan_rdna3_igpu();
    let run_interp = |spec: &kg::AttentionSpec, case: &Case, q: &[f32], k: &[f32], v: &[f32]| {
        let generated = kg::generate(
            &kg::KernelRequest::Attention(spec.clone()),
            &caps,
            &limits(),
        )
        .expect("fragment selected attention generates");
        generated.body.verify().expect("body verifies");
        let lanes = spec.schedule.lanes() as u32;
        let groups = [
            generated.launch.grid[0] / lanes,
            generated.launch.grid[1],
            generated.launch.grid[2],
        ];
        let mut buffers = vec![
            Buffer::from_f32s(q),
            Buffer::from_halves(poot_kernel_ir::Ty::F16, k),
            Buffer::from_halves(poot_kernel_ir::Ty::F16, v),
            Buffer::from_i32s(&case.ids),
            Buffer::from_i32s(&case.pos),
            Buffer::from_f32s(&vec![f32::NAN; case.batch * case.hq * case.lq * case.d]),
        ];
        run(&generated.body, groups, &mut buffers).expect("interp succeeds");
        (generated.body, buffers[5].to_f32s().unwrap())
    };

    for d in [64usize, 256] {
        for (case, br, bc, lanes) in sc002_cases(d) {
            let [q, k, v] = case.operands(11 + d as u64);
            let k_r = round_f16_slice(&k);
            let v_r = round_f16_slice(&v);
            let want = case.reference(&q, &k_r, &v_r);
            let empty_q = if case.label.contains("ratio4_") {
                Some(4)
            } else if case.label.contains("ratio6") {
                Some(3)
            } else {
                None
            };

            let br1_spec = fragment_selected_spec(
                &case,
                1,
                bc,
                lanes,
                poot_target::FragmentLayout::Opaque,
                kg::QOperand::Staged,
                (d, bc),
            );
            let (_, br1_out) = run_interp(&br1_spec, &case, &q, &k, &v);

            let configs: Vec<(kg::QOperand, (usize, usize))> = if d == 64 {
                vec![
                    (kg::QOperand::Staged, (64, bc)),
                    (kg::QOperand::Held, (64, bc)),
                ]
            } else {
                vec![
                    (kg::QOperand::Staged, (256, bc)),
                    (kg::QOperand::Staged, (128, 16)),
                ]
            };
            for (q_op, chunks) in configs {
                let spec = fragment_selected_spec(
                    &case,
                    br,
                    bc,
                    lanes,
                    poot_target::FragmentLayout::Opaque,
                    q_op,
                    chunks,
                );
                let (body, got) = run_interp(&spec, &case, &q, &k, &v);
                assert_eq!(
                    body.workgroup_locals[0].elem_ty,
                    poot_kernel_ir::Ty::U32,
                    "{}: KV_ARRAY must be packed u32",
                    case.label
                );
                check_sc002_output(
                    &format!("{} {:?} {:?}", case.label, q_op, chunks),
                    &case,
                    &got,
                    &want,
                    Some(&br1_out),
                    empty_q,
                );
            }
        }
    }

    // POOT-1796 SC-002: `AttentionSchedule::Tiled` (`FragmentLayout::Opaque`, `F16` KV) with
    // `KeyLayout::Paged { block: 8 }` matches `KeyLayout::Single` bit for bit across multi-query
    // `br = 2` tiles, ignoring poisoned unused pool blocks.
    {
        let block = 8usize;
        let nb = 4usize;
        let lk = nb * block;
        let paged_case = Case {
            label: "sc002_paged_tiled_d64".into(),
            batch: 2,
            hq: 8,
            n_rep: 4,
            lq: 3,
            lk,
            d: 64,
            ratio: 8,
            k: 3,
            pos: vec![5, 19, 31, 7, 22, 29],
            ids: vec![
                -1, -1, -1, // b0 q0
                0, 1, -1, // b0 q1
                0, 2, 3, // b0 q2
                -1, -1, -1, // b1 q0: empty
                1, 2, -1, // b1 q1
                0, 1, 2, // b1 q2
            ],
        };
        let [q, k_contig, v_contig] = paged_case.operands(73);
        let hkv = paged_case.hkv();
        let d = paged_case.d;
        let pool_slots = 9 * block;
        let read_table: Vec<i32> = vec![5, 1, 7, 3, 8, 0, 6, 2]; // block 4 unused & poisoned
        let mut k_pool = vec![f32::NAN; pool_slots * hkv * d];
        let mut v_pool = vec![f32::NAN; pool_slots * hkv * d];
        for b in 0..paged_case.batch {
            for blk in 0..nb {
                let phys_blk = read_table[b * nb + blk] as usize;
                for off in 0..block {
                    let pos_idx = blk * block + off;
                    let phys_slot = phys_blk * block + off;
                    for h in 0..hkv {
                        let src = ((b * hkv + h) * lk + pos_idx) * d;
                        let dst = (phys_slot * hkv + h) * d;
                        k_pool[dst..dst + d].copy_from_slice(&k_contig[src..src + d]);
                        v_pool[dst..dst + d].copy_from_slice(&v_contig[src..src + d]);
                    }
                }
            }
        }
        let single_spec = fragment_selected_spec(
            &paged_case,
            2,
            32,
            64,
            poot_target::FragmentLayout::Opaque,
            kg::QOperand::Staged,
            (64, 32),
        );
        let (_, single_out) = run_interp(&single_spec, &paged_case, &q, &k_contig, &v_contig);
        let paged_spec = kg::AttentionSpec {
            key: poot_graph_ir::KeyLayout::Paged {
                block: NonZeroUsize::new(block).unwrap(),
            },
            ..single_spec
        };
        let generated = kg::generate(&kg::KernelRequest::Attention(paged_spec), &caps, &limits())
            .expect("paged tiled selected attention generates");
        generated.body.verify().expect("paged tiled body verifies");
        let groups = [
            generated.launch.grid[0] / 64,
            generated.launch.grid[1],
            generated.launch.grid[2],
        ];
        let mut bufs = vec![
            Buffer::from_f32s(&q),
            Buffer::from_halves(poot_kernel_ir::Ty::F16, &k_pool),
            Buffer::from_halves(poot_kernel_ir::Ty::F16, &v_pool),
            Buffer::from_i32s(&paged_case.ids),
            Buffer::from_i32s(&paged_case.pos),
            Buffer::from_i32s(&read_table),
            Buffer::from_f32s(&vec![
                f32::NAN;
                paged_case.batch * paged_case.hq * paged_case.lq * d
            ]),
        ];
        run(&generated.body, groups, &mut bufs).expect("paged tiled interp succeeds");
        let paged_out = bufs[6].to_f32s().unwrap();
        for (i, (&g, &w)) in paged_out.iter().zip(&single_out).enumerate() {
            assert!(g.is_finite(), "paged tiled elem {i} is NaN");
            assert_eq!(
                g.to_bits(),
                w.to_bits(),
                "paged tiled elem {i}: got {g}, single {w}"
            );
        }
    }
}

/// POOT-1774 SC-002 on live raw Vulkan (`gfx1151`, `FragmentLayout::Opaque` with aliased `KV_ARRAY` scratch):
/// verifies `br = 2` parity against f64 reference and `br = 1` across `d = 64` and `d = 256` (`<= 32 KiB` LDS).
#[test]
fn the_fragment_selected_attention_br_gt_1_matches_reference_on_vulkan() {
    use poot_codegen::{compile_kernel, kernel_handle};
    use poot_runtime_common::BufferRole;
    use poot_target::{Backend, BufferStorage};
    use poot_vulkan_runtime::VulkanContext;

    let Some(ctx) = poot_runtime_common::device_skip::open_or_skip(
        poot_runtime_common::DeviceBackend::Vulkan,
        VulkanContext::new(),
    ) else {
        return;
    };
    let caps = poot_test_util::device_caps::vulkan_rdna3_igpu();
    let dir = std::env::temp_dir().join("poot-1774-selected-attn-vulkan");
    std::fs::create_dir_all(&dir).unwrap();

    let run_vk =
        |tag: &str, spec: &kg::AttentionSpec, case: &Case, q: &[f32], k: &[f32], v: &[f32]| {
            let generated = kg::generate(
                &kg::KernelRequest::Attention(spec.clone()),
                &caps,
                &limits(),
            )
            .expect("generate vulkan selected attention");
            let artifact = compile_kernel(
                &generated.body,
                Backend::SpirvVulkan,
                &dir.join(format!("{tag}.spv")),
            )
            .expect("compile spirv");
            let kernel = kernel_handle(&generated.body, &artifact).expect("kernel handle");
            let upload = |role: BufferRole, storage: BufferStorage, elems: usize, bytes: &[u8]| {
                let buf = ctx.alloc_storage(role, storage, elems).unwrap();
                buf.write_with(0, bytes.len(), &mut |range, out| {
                    out.copy_from_slice(&bytes[range]);
                })
                .unwrap();
                buf
            };
            let q_buf = upload(
                BufferRole::Input,
                BufferStorage::f32(),
                q.len(),
                &encode_f32_bytes(q),
            );
            let k_buf = upload(
                BufferRole::Input,
                BufferStorage::f16(),
                k.len(),
                &encode_f16_bytes(k),
            );
            let v_buf = upload(
                BufferRole::Input,
                BufferStorage::f16(),
                v.len(),
                &encode_f16_bytes(v),
            );
            let ids_buf = upload(
                BufferRole::Input,
                BufferStorage::i32(),
                case.ids.len(),
                &encode_i32_bytes(&case.ids),
            );
            let pos_buf = upload(
                BufferRole::Input,
                BufferStorage::i32(),
                case.pos.len(),
                &encode_i32_bytes(&case.pos),
            );
            let out_elems = case.batch * case.hq * case.lq * case.d;
            let out_buf = ctx
                .alloc_storage(BufferRole::Output, BufferStorage::f32(), out_elems)
                .unwrap();
            ctx.dispatch(
                &kernel,
                generated.body.workgroup_size,
                generated.launch.grid,
                &[&q_buf, &k_buf, &v_buf, &ids_buf, &pos_buf, &out_buf],
            )
            .expect("vulkan dispatch");
            let mut out_bytes = vec![0u8; out_elems * 4];
            out_buf.read_bytes(&mut out_bytes).unwrap();
            decode_f32_bytes(&out_bytes)
        };

    for d in [64usize, 256] {
        for (case, br, bc, lanes) in sc002_cases(d) {
            let [q, k, v] = case.operands(31 + d as u64);
            let k_r = round_f16_slice(&k);
            let v_r = round_f16_slice(&v);
            let want = case.reference(&q, &k_r, &v_r);
            let empty_q = if case.label.contains("ratio4_") {
                Some(4)
            } else if case.label.contains("ratio6") {
                Some(3)
            } else {
                None
            };
            let br1_spec = fragment_selected_spec(
                &case,
                1,
                bc,
                lanes,
                poot_target::FragmentLayout::Opaque,
                kg::QOperand::Staged,
                (d, bc),
            );
            let br2_spec = fragment_selected_spec(
                &case,
                br,
                bc,
                lanes,
                poot_target::FragmentLayout::Opaque,
                kg::QOperand::Staged,
                (d, bc),
            );
            assert!(br2_spec.tiled_lds_bytes().unwrap().unwrap() <= 32_768);
            let br1_out = run_vk(&format!("{}_br1", case.label), &br1_spec, &case, &q, &k, &v);
            let br2_out = run_vk(
                &format!("{}_br{br}", case.label),
                &br2_spec,
                &case,
                &q,
                &k,
                &v,
            );
            check_sc002_output(
                &format!("vulkan {}", case.label),
                &case,
                &br2_out,
                &want,
                Some(&br1_out),
                empty_q,
            );
        }
    }

    // POOT-1788 SC-001 on live Vulkan: batched clustered Streaming and SplitKv at n_rep = 8, dv = 256,
    // lanes = 128, cluster = 32 (8,448 B <= 16,384 B LDS) match the f64 reference.
    let (sc001_case, _, _, _) = sc002_cases(256).into_iter().next().unwrap();
    let [sq, sk, sv] = sc001_case.operands(71);
    let swant = sc001_case.reference(&sq, &sk, &sv);
    let vk_upload_buf = |role: BufferRole, storage: BufferStorage, elems: usize, bytes: &[u8]| {
        let buf = ctx.alloc_storage(role, storage, elems).unwrap();
        buf.write_with(0, bytes.len(), &mut |range, out| {
            out.copy_from_slice(&bytes[range]);
        })
        .unwrap();
        buf
    };
    let sq_buf = vk_upload_buf(
        BufferRole::Input,
        BufferStorage::f32(),
        sq.len(),
        &encode_f32_bytes(&sq),
    );
    let sk_buf = vk_upload_buf(
        BufferRole::Input,
        BufferStorage::f32(),
        sk.len(),
        &encode_f32_bytes(&sk),
    );
    let sv_buf = vk_upload_buf(
        BufferRole::Input,
        BufferStorage::f32(),
        sv.len(),
        &encode_f32_bytes(&sv),
    );
    let sids_buf = vk_upload_buf(
        BufferRole::Input,
        BufferStorage::i32(),
        sc001_case.ids.len(),
        &encode_i32_bytes(&sc001_case.ids),
    );
    let spos_buf = vk_upload_buf(
        BufferRole::Input,
        BufferStorage::i32(),
        sc001_case.pos.len(),
        &encode_i32_bytes(&sc001_case.pos),
    );
    let sout_elems = sc001_case.batch * sc001_case.hq * sc001_case.lq * sc001_case.d;
    for splits in [None, Some(3usize)] {
        let spec = kg::AttentionSpec {
            kv: kg::KvLane::F32,
            batch: sc001_case.batch,
            hq: sc001_case.hq,
            n_rep: sc001_case.n_rep,
            lq: sc001_case.lq,
            lk: sc001_case.lk,
            dk: 256,
            dv: 256,
            key: poot_graph_ir::KeyLayout::Single,
            score: kg::ScoreTransform::Scale {
                scale_bits: sc001_case.scale().to_bits(),
            },
            mask: kg::MaskKind::Blocks {
                ratio: sc001_case.ratio,
                k: sc001_case.k,
            },
            bound: kg::KeyBound::Static,
            sink: kg::AttentionSink::Absent,
            schedule: match splits {
                None => kg::AttentionSchedule::Streaming {
                    lanes: 128,
                    walk: walk_for(256),
                },
                Some(s) => kg::AttentionSchedule::SplitKv {
                    lanes: 128,
                    splits: s,
                    min_units: 1,
                    walk: walk_for(256),
                },
            },
            precision: poot_graph_ir::OperandPrecision::Exact,
        };
        assert!(spec.clustered_lds_bytes().unwrap() <= 16_384);
        let generated = kg::generate(
            &kg::KernelRequest::Attention(spec.clone()),
            &caps,
            &limits(),
        )
        .expect("generate vulkan clustered");
        let tag = match splits {
            None => "sc001_clustered_streaming",
            Some(_) => "sc001_clustered_splitkv",
        };
        let artifact = compile_kernel(
            &generated.body,
            Backend::SpirvVulkan,
            &dir.join(format!("{tag}.spv")),
        )
        .expect("compile clustered spirv");
        let kernel = kernel_handle(&generated.body, &artifact).expect("clustered handle");
        let got = match splits {
            None => {
                let out_buf = ctx
                    .alloc_storage(BufferRole::Output, BufferStorage::f32(), sout_elems)
                    .unwrap();
                ctx.dispatch(
                    &kernel,
                    generated.body.workgroup_size,
                    generated.launch.grid,
                    &[&sq_buf, &sk_buf, &sv_buf, &sids_buf, &spos_buf, &out_buf],
                )
                .expect("vulkan clustered streaming dispatch");
                let mut out_bytes = vec![0u8; sout_elems * 4];
                out_buf.read_bytes(&mut out_bytes).unwrap();
                decode_f32_bytes(&out_bytes)
            }
            Some(_) => {
                let partial_elems = spec.partial_elems().unwrap();
                let partial_buf = ctx
                    .alloc_storage(BufferRole::Output, BufferStorage::f32(), partial_elems)
                    .unwrap();
                ctx.dispatch(
                    &kernel,
                    generated.body.workgroup_size,
                    generated.launch.grid,
                    &[
                        &sq_buf,
                        &sk_buf,
                        &sv_buf,
                        &sids_buf,
                        &spos_buf,
                        &partial_buf,
                    ],
                )
                .expect("vulkan clustered split stage1 dispatch");
                let combine_spec = kg::AttentionCombineSpec::of(&spec).unwrap();
                let combine_gen = kg::generate(
                    &kg::KernelRequest::AttentionCombine(combine_spec),
                    &caps,
                    &limits(),
                )
                .unwrap();
                let combine_art = compile_kernel(
                    &combine_gen.body,
                    Backend::SpirvVulkan,
                    &dir.join("sc001_clustered_combine.spv"),
                )
                .unwrap();
                let combine_kernel = kernel_handle(&combine_gen.body, &combine_art).unwrap();
                let out_buf = ctx
                    .alloc_storage(BufferRole::Output, BufferStorage::f32(), sout_elems)
                    .unwrap();
                ctx.dispatch(
                    &combine_kernel,
                    combine_gen.body.workgroup_size,
                    combine_gen.launch.grid,
                    &[&partial_buf, &out_buf],
                )
                .expect("vulkan clustered combine dispatch");
                let mut out_bytes = vec![0u8; sout_elems * 4];
                out_buf.read_bytes(&mut out_bytes).unwrap();
                decode_f32_bytes(&out_bytes)
            }
        };
        assert_eq!(got.len(), swant.len());
        for (i, (&g, &w)) in got.iter().zip(&swant).enumerate() {
            let q_idx = (i / sc001_case.d) % sc001_case.lq;
            if q_idx == 4 {
                if splits.is_none() {
                    assert_eq!(g, 0.0, "vulkan {tag} empty q4 elem {i}");
                }
                continue;
            }
            assert!(
                g.is_finite() && (f64::from(g) - w).abs() <= 1e-5 * (1.0 + w.abs()),
                "vulkan {tag} elem {i}: got {g}, want {w}"
            );
        }
    }
}

/// POOT-1774 SC-002 on live ROCm (`gfx1151`, `Declared(LaneMap::Rdna3)`): verifies `br = 2` parity against
/// f64 reference and `br = 1` across `d = 64` and `d = 256` (`<= 32 KiB` LDS).
#[test]
fn the_fragment_selected_attention_br_gt_1_matches_reference_on_rocm() {
    use poot_codegen::{compile_kernel, kernel_handle};
    use poot_rocm_runtime::{KernargSlot, RocmContext, RocmError};
    use poot_runtime_common::BufferRole;
    use poot_target::{AmdArch, Backend, BufferStorage};

    let ctx = match RocmContext::new() {
        Ok(ctx) => ctx,
        Err(error @ (RocmError::LibraryNotFound(_) | RocmError::NoGpuAgent)) => {
            poot_runtime_common::device_skip::open_or_skip::<(), _>(
                poot_runtime_common::DeviceBackend::Rocm,
                Err(error),
            );
            return;
        }
        Err(error) => panic!("{error}"),
    };
    let arch = AmdArch::from_isa_name(ctx.isa_name(), ctx.wavefront()).expect("classify ROCm arch");
    let backend = Backend::AmdGcn(arch);
    let caps = poot_test_util::device_caps::default_caps_for(backend);
    let dir = std::env::temp_dir().join("poot-1774-selected-attn-rocm");
    std::fs::create_dir_all(&dir).unwrap();

    let elements = [
        BufferStorage::f32().element(),
        BufferStorage::f16().element(),
        BufferStorage::f16().element(),
        BufferStorage::i32().element(),
        BufferStorage::i32().element(),
        BufferStorage::f32().element(),
    ];

    let run_rocm =
        |tag: &str, spec: &kg::AttentionSpec, case: &Case, q: &[f32], k: &[f32], v: &[f32]| {
            let generated = kg::generate(
                &kg::KernelRequest::Attention(spec.clone()),
                &caps,
                &limits(),
            )
            .expect("generate rocm selected attention");
            let artifact =
                compile_kernel(&generated.body, backend, &dir.join(format!("{tag}.hsaco")))
                    .expect("compile hsaco");
            let compiled = kernel_handle(&generated.body, &artifact).expect("kernel handle");
            let module = ctx.load_hsaco(&compiled).expect("load hsaco");
            let kernel = ctx
                .lookup_kernel(&module, compiled.entry_point())
                .expect("lookup kernel");
            let upload = |role: BufferRole, storage: BufferStorage, elems: usize, bytes: &[u8]| {
                let buf = ctx.allocate(role, storage, elems).unwrap();
                ctx.write_with(&buf, 0, bytes.len(), &mut |range, out| {
                    out.copy_from_slice(&bytes[range]);
                })
                .unwrap();
                buf
            };
            let q_buf = upload(
                BufferRole::Input,
                BufferStorage::f32(),
                q.len(),
                &encode_f32_bytes(q),
            );
            let k_buf = upload(
                BufferRole::Input,
                BufferStorage::f16(),
                k.len(),
                &encode_f16_bytes(k),
            );
            let v_buf = upload(
                BufferRole::Input,
                BufferStorage::f16(),
                v.len(),
                &encode_f16_bytes(v),
            );
            let ids_buf = upload(
                BufferRole::Input,
                BufferStorage::i32(),
                case.ids.len(),
                &encode_i32_bytes(&case.ids),
            );
            let pos_buf = upload(
                BufferRole::Input,
                BufferStorage::i32(),
                case.pos.len(),
                &encode_i32_bytes(&case.pos),
            );
            let out_elems = case.batch * case.hq * case.lq * case.d;
            let out_buf = ctx
                .allocate(BufferRole::Output, BufferStorage::f32(), out_elems)
                .unwrap();
            let buffers = [&q_buf, &k_buf, &v_buf, &ids_buf, &pos_buf, &out_buf];
            let slots: Vec<_> = buffers
                .iter()
                .map(|b| KernargSlot::at_base(b, b.elem_count() as u64))
                .collect();
            let kernarg = ctx.bind_kernarg(&kernel, &slots).unwrap();
            let wg = generated.body.workgroup_size;
            let grid = generated.launch.grid;
            ctx.dispatch(
                &kernel,
                &kernarg,
                &elements,
                (grid[0], grid[1], grid[2]),
                (wg[0], wg[1], wg[2]),
            )
            .expect("rocm dispatch");
            let mut out_bytes = vec![0u8; out_elems * 4];
            ctx.read_bytes(&out_buf, &mut out_bytes).unwrap();
            decode_f32_bytes(&out_bytes)
        };

    for d in [64usize, 256] {
        for (case, br, bc, lanes) in sc002_cases(d) {
            let [q, k, v] = case.operands(51 + d as u64);
            let k_r = round_f16_slice(&k);
            let v_r = round_f16_slice(&v);
            let want = case.reference(&q, &k_r, &v_r);
            let empty_q = if case.label.contains("ratio4_") {
                Some(4)
            } else if case.label.contains("ratio6") {
                Some(3)
            } else {
                None
            };
            let br1_spec = fragment_selected_spec(
                &case,
                1,
                bc,
                lanes,
                poot_target::FragmentLayout::Declared(poot_target::LaneMap::Rdna3),
                kg::QOperand::Staged,
                (d, bc),
            );
            let br2_spec = fragment_selected_spec(
                &case,
                br,
                bc,
                lanes,
                poot_target::FragmentLayout::Declared(poot_target::LaneMap::Rdna3),
                kg::QOperand::Staged,
                (d, bc),
            );
            assert!(br2_spec.tiled_lds_bytes().unwrap().unwrap() <= 32_768);
            let br1_out = run_rocm(&format!("{}_br1", case.label), &br1_spec, &case, &q, &k, &v);
            let br2_out = run_rocm(
                &format!("{}_br{br}", case.label),
                &br2_spec,
                &case,
                &q,
                &k,
                &v,
            );
            check_sc002_output(
                &format!("rocm {}", case.label),
                &case,
                &br2_out,
                &want,
                Some(&br1_out),
                empty_q,
            );

            // POOT-1788 SC-002 on live ROCm: verify warp_row_softmax (waves_n == 1, zero softmax LDS)
            // across overlapping, disjoint, partial-budget, and empty/tail selections.
            let wrs_lanes = if br == 4 { 64 } else { 32 };
            let wrs_spec = fragment_selected_spec(
                &case,
                br,
                bc,
                wrs_lanes,
                poot_target::FragmentLayout::Declared(poot_target::LaneMap::Rdna3),
                kg::QOperand::Staged,
                (d, bc),
            );
            let wrs_out = run_rocm(
                &format!("{}_wrs_br{br}_l{wrs_lanes}", case.label),
                &wrs_spec,
                &case,
                &q,
                &k,
                &v,
            );
            check_sc002_output(
                &format!("rocm wrs {}", case.label),
                &case,
                &wrs_out,
                &want,
                Some(&br1_out),
                empty_q,
            );

            // POOT-1788 SC-002 on live ROCm: verify the 128-lane bc = 64 (64, 16) Declared(Rdna3)
            // schedule (24,064 B <= 32,768 B) at d = 256 across all adversarial cases.
            if d == 256 {
                let fast_spec = fragment_selected_spec(
                    &case,
                    br,
                    64,
                    128,
                    poot_target::FragmentLayout::Declared(poot_target::LaneMap::Rdna3),
                    kg::QOperand::Staged,
                    (64, 16),
                );
                assert_eq!(fast_spec.tiled_lds_bytes().unwrap().unwrap(), 24_064);
                let fast_out = run_rocm(
                    &format!("{}_fast_bc64_l128", case.label),
                    &fast_spec,
                    &case,
                    &q,
                    &k,
                    &v,
                );
                if let Ok(out) = std::process::Command::new("llvm-readelf")
                    .args(["--notes"])
                    .arg(dir.join(format!("{}_fast_bc64_l128.hsaco", case.label)))
                    .output()
                    && out.status.success()
                {
                    let notes = String::from_utf8_lossy(&out.stdout);
                    let parse_note = |key: &str| -> usize {
                        notes
                            .lines()
                            .find(|l| l.contains(key))
                            .and_then(|l| l.split(':').nth(1))
                            .and_then(|s| s.trim().parse().ok())
                            .unwrap_or_else(|| panic!("missing {key} in HSACO notes"))
                    };
                    let grp = parse_note(".group_segment_fixed_size:");
                    let priv_sz = parse_note(".private_segment_fixed_size:");
                    assert_eq!(grp, 24_064, "ROCm fast SelectedAttention group LDS");
                    assert_eq!(priv_sz, 0, "ROCm fast SelectedAttention must not spill");
                }
                check_sc002_output(
                    &format!("rocm fast {}", case.label),
                    &case,
                    &fast_out,
                    &want,
                    Some(&br1_out),
                    empty_q,
                );
            }
        }
    }

    // POOT-1788 SC-001 on live ROCm: batched clustered Streaming and SplitKv at n_rep = 8, dv = 256,
    // lanes = 128, cluster = 32 declare <= 16,384 B of LDS (8,448 B) and match the f64 reference.
    let (sc001_case, _, _, _) = sc002_cases(256).into_iter().next().unwrap();
    let [sq, sk, sv] = sc001_case.operands(89);
    let swant = sc001_case.reference(&sq, &sk, &sv);
    let f32_elements = [
        BufferStorage::f32().element(),
        BufferStorage::f32().element(),
        BufferStorage::f32().element(),
        BufferStorage::i32().element(),
        BufferStorage::i32().element(),
        BufferStorage::f32().element(),
    ];
    let upload_f32 = |role: BufferRole, storage: BufferStorage, elems: usize, bytes: &[u8]| {
        let buf = ctx.allocate(role, storage, elems).unwrap();
        ctx.write_with(&buf, 0, bytes.len(), &mut |range, out| {
            out.copy_from_slice(&bytes[range]);
        })
        .unwrap();
        buf
    };
    let sq_buf = upload_f32(
        BufferRole::Input,
        BufferStorage::f32(),
        sq.len(),
        &encode_f32_bytes(&sq),
    );
    let sk_buf = upload_f32(
        BufferRole::Input,
        BufferStorage::f32(),
        sk.len(),
        &encode_f32_bytes(&sk),
    );
    let sv_buf = upload_f32(
        BufferRole::Input,
        BufferStorage::f32(),
        sv.len(),
        &encode_f32_bytes(&sv),
    );
    let sids_buf = upload_f32(
        BufferRole::Input,
        BufferStorage::i32(),
        sc001_case.ids.len(),
        &encode_i32_bytes(&sc001_case.ids),
    );
    let spos_buf = upload_f32(
        BufferRole::Input,
        BufferStorage::i32(),
        sc001_case.pos.len(),
        &encode_i32_bytes(&sc001_case.pos),
    );
    let sout_elems = sc001_case.batch * sc001_case.hq * sc001_case.lq * sc001_case.d;
    for splits in [None, Some(3usize)] {
        let spec = kg::AttentionSpec {
            kv: kg::KvLane::F32,
            batch: sc001_case.batch,
            hq: sc001_case.hq,
            n_rep: sc001_case.n_rep,
            lq: sc001_case.lq,
            lk: sc001_case.lk,
            dk: 256,
            dv: 256,
            key: poot_graph_ir::KeyLayout::Single,
            score: kg::ScoreTransform::Scale {
                scale_bits: sc001_case.scale().to_bits(),
            },
            mask: kg::MaskKind::Blocks {
                ratio: sc001_case.ratio,
                k: sc001_case.k,
            },
            bound: kg::KeyBound::Static,
            sink: kg::AttentionSink::Absent,
            schedule: match splits {
                None => kg::AttentionSchedule::Streaming {
                    lanes: 128,
                    walk: walk_for(256),
                },
                Some(s) => kg::AttentionSchedule::SplitKv {
                    lanes: 128,
                    splits: s,
                    min_units: 1,
                    walk: walk_for(256),
                },
            },
            precision: poot_graph_ir::OperandPrecision::Exact,
        };
        assert_eq!(spec.clustered_lds_bytes(), Some(8_448));
        let generated = kg::generate(
            &kg::KernelRequest::Attention(spec.clone()),
            &caps,
            &limits(),
        )
        .expect("generate rocm clustered");
        let tag = match splits {
            None => "sc001_rocm_streaming",
            Some(_) => "sc001_rocm_splitkv",
        };
        let hsaco_path = dir.join(format!("{tag}.hsaco"));
        let artifact =
            compile_kernel(&generated.body, backend, &hsaco_path).expect("compile clustered hsaco");
        if let Ok(out) = std::process::Command::new("llvm-readelf")
            .args(["--notes"])
            .arg(&hsaco_path)
            .output()
            && out.status.success()
        {
            let notes = String::from_utf8_lossy(&out.stdout);
            let parse_note = |key: &str| -> usize {
                notes
                    .lines()
                    .find(|l| l.contains(key))
                    .and_then(|l| l.split(':').nth(1))
                    .and_then(|s| s.trim().parse().ok())
                    .unwrap_or_else(|| panic!("missing {key} in HSACO notes"))
            };
            let grp = parse_note(".group_segment_fixed_size:");
            let priv_sz = parse_note(".private_segment_fixed_size:");
            assert!(
                grp <= 16_384,
                "SC-001 {tag}: expected group <= 16,384 B, got {grp}"
            );
            assert_eq!(grp, 8_448, "SC-001 {tag}: exact batched LDS");
            assert_eq!(priv_sz, 0, "SC-001 {tag}: zero register spill");
        }
        let compiled = kernel_handle(&generated.body, &artifact).expect("clustered handle");
        let module = ctx.load_hsaco(&compiled).expect("load clustered hsaco");
        let kernel = ctx
            .lookup_kernel(&module, compiled.entry_point())
            .expect("lookup clustered kernel");
        let got = match splits {
            None => {
                let out_buf = ctx
                    .allocate(BufferRole::Output, BufferStorage::f32(), sout_elems)
                    .unwrap();
                let bufs = [&sq_buf, &sk_buf, &sv_buf, &sids_buf, &spos_buf, &out_buf];
                let slots: Vec<_> = bufs
                    .iter()
                    .map(|b| KernargSlot::at_base(b, b.elem_count() as u64))
                    .collect();
                let kernarg = ctx.bind_kernarg(&kernel, &slots).unwrap();
                let wg = generated.body.workgroup_size;
                let grid = generated.launch.grid;
                ctx.dispatch(
                    &kernel,
                    &kernarg,
                    &f32_elements,
                    (grid[0], grid[1], grid[2]),
                    (wg[0], wg[1], wg[2]),
                )
                .expect("rocm clustered streaming dispatch");
                let mut out_bytes = vec![0u8; sout_elems * 4];
                ctx.read_bytes(&out_buf, &mut out_bytes).unwrap();
                decode_f32_bytes(&out_bytes)
            }
            Some(_) => {
                let partial_elems = spec.partial_elems().unwrap();
                let partial_buf = ctx
                    .allocate(BufferRole::Output, BufferStorage::f32(), partial_elems)
                    .unwrap();
                let bufs = [
                    &sq_buf,
                    &sk_buf,
                    &sv_buf,
                    &sids_buf,
                    &spos_buf,
                    &partial_buf,
                ];
                let slots: Vec<_> = bufs
                    .iter()
                    .map(|b| KernargSlot::at_base(b, b.elem_count() as u64))
                    .collect();
                let kernarg = ctx.bind_kernarg(&kernel, &slots).unwrap();
                let wg = generated.body.workgroup_size;
                let grid = generated.launch.grid;
                ctx.dispatch(
                    &kernel,
                    &kernarg,
                    &f32_elements,
                    (grid[0], grid[1], grid[2]),
                    (wg[0], wg[1], wg[2]),
                )
                .expect("rocm clustered split stage1 dispatch");
                let combine_spec = kg::AttentionCombineSpec::of(&spec).unwrap();
                let combine_gen = kg::generate(
                    &kg::KernelRequest::AttentionCombine(combine_spec),
                    &caps,
                    &limits(),
                )
                .unwrap();
                let combine_art = compile_kernel(
                    &combine_gen.body,
                    backend,
                    &dir.join("sc001_rocm_combine.hsaco"),
                )
                .unwrap();
                let combine_compiled = kernel_handle(&combine_gen.body, &combine_art).unwrap();
                let combine_mod = ctx.load_hsaco(&combine_compiled).unwrap();
                let combine_kernel = ctx
                    .lookup_kernel(&combine_mod, combine_compiled.entry_point())
                    .unwrap();
                let out_buf = ctx
                    .allocate(BufferRole::Output, BufferStorage::f32(), sout_elems)
                    .unwrap();
                let cbufs = [&partial_buf, &out_buf];
                let cslots: Vec<_> = cbufs
                    .iter()
                    .map(|b| KernargSlot::at_base(b, b.elem_count() as u64))
                    .collect();
                let ckernarg = ctx.bind_kernarg(&combine_kernel, &cslots).unwrap();
                let cwg = combine_gen.body.workgroup_size;
                let cgrid = combine_gen.launch.grid;
                let celem = [
                    BufferStorage::f32().element(),
                    BufferStorage::f32().element(),
                ];
                ctx.dispatch(
                    &combine_kernel,
                    &ckernarg,
                    &celem,
                    (cgrid[0], cgrid[1], cgrid[2]),
                    (cwg[0], cwg[1], cwg[2]),
                )
                .expect("rocm clustered combine dispatch");
                let mut out_bytes = vec![0u8; sout_elems * 4];
                ctx.read_bytes(&out_buf, &mut out_bytes).unwrap();
                decode_f32_bytes(&out_bytes)
            }
        };
        assert_eq!(got.len(), swant.len());
        for (i, (&g, &w)) in got.iter().zip(&swant).enumerate() {
            let q_idx = (i / sc001_case.d) % sc001_case.lq;
            if q_idx == 4 {
                if splits.is_none() {
                    assert_eq!(g, 0.0, "rocm {tag} empty q4 elem {i}");
                }
                continue;
            }
            assert!(
                g.is_finite() && (f64::from(g) - w).abs() <= 1e-5 * (1.0 + w.abs()),
                "rocm {tag} elem {i}: got {g}, want {w}"
            );
        }
    }
}
