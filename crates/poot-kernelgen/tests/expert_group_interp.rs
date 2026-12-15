//! The block-aligned expert grouping (POOT-1451) on the kernel-IR reference interpreter, without a GPU: the grouping
//! kernel against an independent layout over routings that break a naive grouping (every row on one expert, experts
//! with no rows, one expert past the table, ids outside it, more experts than rows), and the tiled indexed
//! contraction over the grouping against each row's own expert.

use poot_graph_ir::ExpertGrouping;
use poot_kernel_ir::interp::{Buffer, run};
use poot_kernelgen as kg;

fn limits() -> kg::BodyLimits {
    kg::BodyLimits {
        max_instructions: std::num::NonZeroUsize::new(1 << 20).unwrap(),
        max_locals: std::num::NonZeroUsize::new(1 << 16).unwrap(),
    }
}

/// The grouping the kernel computes for `ids` over `experts` experts in tiles of `block`.
fn run_group(ids: &[i32], experts: usize, block: usize) -> Vec<i32> {
    let generated = kg::generate(
        &kg::KernelRequest::ExpertGroup(kg::ExpertGroupSpec {
            experts,
            block,
            stage: kg::ExpertGroupStage::Single,
        }),
        &poot_test_util::device_caps::wgpu_rdna3_igpu(),
        &limits(),
    )
    .unwrap();
    let wg = generated.body.workgroup_size[0];
    let words = ExpertGrouping {
        rows: ids.len(),
        experts,
        block,
    }
    .len();
    let mut buffers = [Buffer::from_i32s(ids), Buffer::from_i32s(&vec![-7; words])];
    run(
        &generated.body,
        [generated.launch.grid[0].div_ceil(wg), 1, 1],
        &mut buffers,
    )
    .unwrap_or_else(|e| panic!("{ids:?} over {experts} experts, block {block}: {e}"));
    buffers[1].to_i32s().unwrap()
}

/// The layout the kernel must write, built bucket by bucket from the rows of each.
fn reference(ids: &[i32], experts: usize, block: usize) -> Vec<i32> {
    let layout = ExpertGrouping {
        rows: ids.len(),
        experts,
        block,
    };
    let bucket = |id: i32| {
        usize::try_from(id)
            .ok()
            .filter(|&e| e < experts)
            .unwrap_or(experts)
    };
    let sentinel = ids.len() as i32;
    let (mut order, mut tiles) = (Vec::new(), Vec::new());
    for b in 0..=experts {
        let rows: Vec<i32> = (0..ids.len())
            .filter(|&r| bucket(ids[r]) == b)
            .map(|r| r as i32)
            .collect();
        for chunk in rows.chunks(block) {
            order.extend_from_slice(chunk);
            order.resize(order.len() + block - chunk.len(), sentinel);
            tiles.push(b as i32);
        }
    }
    order.resize(layout.positions(), sentinel);
    tiles.resize(layout.tiles(), experts as i32);
    order.extend(tiles);
    order
}

fn assert_grouped(label: &str, ids: &[i32], experts: usize) {
    for block in [1, 3, 4, 16, 64] {
        assert_eq!(
            run_group(ids, experts, block),
            reference(ids, experts, block),
            "{label}, block {block}"
        );
    }
}

/// The kernel's grouping is the layout on every adversarial routing and block: each bucket's rows in row order
/// from its first tile, its run padded with the sentinel, each tile naming its bucket, and the tail past the padded
/// total all sentinels and empty tiles.
///
/// Mutation (observed red): round a bucket's padded size down instead of up in `expert_group` (`padded`'s `block -
/// 1` dropped); the next bucket starts inside the previous one's last tile and the layouts differ (`one expert gets
/// every row, block 4`).
#[test]
fn the_grouping_pads_each_experts_rows_to_whole_tiles() {
    let cycle = |rows: usize, experts: i32| -> Vec<i32> {
        (0..rows as i32).map(|r| (r * 5 + 3) % experts).collect()
    };
    assert_grouped("one expert gets every row", &[2; 37], 4);
    assert_grouped("one row", &[1], 4);
    assert_grouped("experts without rows", &[3, 3, 0, 3, 0, 0, 3], 6);
    assert_grouped("last expert only", &[5, 5, 5], 6);
    assert_grouped("ties keep the row order", &[1, 0, 1, 0, 1, 0, 1, 0], 2);
    assert_grouped("a mixed routing over the lanes", &cycle(301, 7), 7);
    assert_grouped("more experts than rows", &cycle(5, 40), 40);
    assert_grouped("more buckets than lanes", &cycle(700, 300), 300);
}

/// A row whose id is outside `0..experts` lands in the last bucket, whose tiles name no expert, in row order: it is
/// never dropped or given another expert's tile.
///
/// Mutation (observed red): drop the negative test from `bad` (only `id >= experts` is bucketed last); a negative
/// id keys below expert 0, no lane's bucket claims it, and the layouts differ (`bad ids, block 1`).
#[test]
fn an_invalid_expert_id_lands_in_the_last_bucket_and_is_never_dropped() {
    let ids = [2, -1, 0, 4, i32::MIN, 1, i32::MAX, 0, 1_000_000_000, 3, -7];
    assert_grouped("bad ids", &ids, 4);
    let grouping = run_group(&ids, 4, 4);
    let layout = ExpertGrouping {
        rows: ids.len(),
        experts: 4,
        block: 4,
    };
    let invalid: Vec<i32> = (0..layout.tiles())
        .filter(|&t| grouping[layout.positions() + t] == 4)
        .flat_map(|t| grouping[t * 4..(t + 1) * 4].to_vec())
        .filter(|&row| row < ids.len() as i32)
        .collect();
    assert_eq!(invalid, [1, 3, 4, 6, 8, 10]);
    assert_grouped("only bad ids", &[-1, 9, -4], 4);
}

const EXPERTS: usize = 4;
const K: usize = 6;
const N: usize = 5;

fn weights() -> Vec<f32> {
    (0..EXPERTS * K * N)
        .map(|i| ((i * 7 + 3) % 11) as f32 * 0.25 - 1.25)
        .collect()
}

/// The tiled indexed contraction (f32 weight, `[E, K, N]`) of `x [rows, K]` over its rows grouped from `ids`, on
/// the interpreter: the block the cost model picks for the shape, its tiling, and the grouping kernel's grouping.
fn run_grouped(x: &[f32], ids: &[i32]) -> Vec<f32> {
    let caps = poot_test_util::device_caps::wgpu_rdna3_igpu();
    let rows = ids.len();
    let shape = |block| kg::TiledShape {
        blocks: 1,
        m_per_block: rows,
        out_per_block: N,
        k: K,
        layout: kg::WeightLayout::Kn,
        rows: kg::TiledRows::Grouped {
            groups: EXPERTS + 1,
            block,
        },
        narrowed: None,
        weight: kg::StagedWeight::Dense { bits: 32 },
        activation_stored: None,
    };
    let block = kg::RegisterTiling::grouped_block(&[shape(0)], &caps).expect("a block");
    let tiling = kg::RegisterTiling::choose(shape(block), &caps);
    assert_eq!(tiling.output_tile().0, block, "{tiling:?}");
    let schedule = tiling.schedule();
    let positions = shape(block).grid_rows();
    let threads = schedule.grid_threads(1, positions, N) as u32;
    let kg::Schedule::RegisterTiled { lanes, .. } = schedule else {
        panic!("the interpreter runs the scalar tiling: {schedule:?}");
    };
    let tiles = threads / lanes.get().pow(2);
    let request =
        kg::KernelRequest::Contraction(kg::ContractionSpec::Indexed(kg::IndexedContraction {
            schedule,
            layout: kg::WeightLayout::Kn,
            weight: poot_target::BufferStorage::f32(),
            epilogue: None,
            grid: [threads, 1, 1],
            meta: vec![
                K as u32,
                N as u32,
                positions as u32,
                tiles,
                0,
                EXPERTS as u32,
            ],
            precision: poot_graph_ir::OperandPrecision::Exact,
        }));
    let generated = kg::generate(&request, &caps, &limits()).unwrap();
    let wg = generated.body.workgroup_size[0];
    let mut buffers = [
        Buffer::from_f32s(x),
        Buffer::from_f32s(&weights()),
        Buffer::from_i32s(&run_group(ids, EXPERTS, block)),
        Buffer::from_u32s(generated.launch.meta.as_ref().unwrap()),
        Buffer::from_f32s(&vec![f32::MIN; rows * N]),
    ];
    run(
        &generated.body,
        [generated.launch.grid[0] / wg, generated.launch.grid[1], 1],
        &mut buffers,
    )
    .unwrap();
    buffers[4].to_f32s().unwrap()
}

/// The grouping the multi-workgroup 3-stage pipeline computes for `ids` over `experts` experts in
/// tiles of `block`.
fn run_group_parallel(ids: &[i32], experts: usize, block: usize) -> Vec<i32> {
    let caps = poot_test_util::device_caps::wgpu_rdna3_igpu();
    let buckets = experts + 1;
    let groups = ids.len().div_ceil(kg::EXPERT_GROUP_TILE_ROWS);
    let hist = kg::generate(
        &kg::KernelRequest::ExpertGroup(kg::ExpertGroupSpec {
            experts,
            block,
            stage: kg::ExpertGroupStage::Histogram { groups },
        }),
        &caps,
        &limits(),
    )
    .unwrap();
    let prefix = kg::generate(
        &kg::KernelRequest::ExpertGroup(kg::ExpertGroupSpec {
            experts,
            block,
            stage: kg::ExpertGroupStage::Prefix,
        }),
        &caps,
        &limits(),
    )
    .unwrap();
    let scatter = kg::generate(
        &kg::KernelRequest::ExpertGroup(kg::ExpertGroupSpec {
            experts,
            block,
            stage: kg::ExpertGroupStage::Scatter { groups },
        }),
        &caps,
        &limits(),
    )
    .unwrap();

    for (label, generated) in [("hist", &hist), ("prefix", &prefix), ("scatter", &scatter)] {
        generated
            .body
            .verify()
            .unwrap_or_else(|e| panic!("{label} failed kernel-ir verify: {e}"));
    }

    let mut counts_buf = Buffer::from_u32s(&vec![0xdead_beef; groups * buckets]);
    let mut offsets_buf = Buffer::from_u32s(&vec![0xbaad_f00d; (groups + 1) * buckets + 1]);
    let words = ExpertGrouping {
        rows: ids.len(),
        experts,
        block,
    }
    .len();
    let mut out_buf = Buffer::from_i32s(&vec![-7; words]);
    let ids_buf = Buffer::from_i32s(ids);

    // Stage 1: Histogram
    let mut bufs1 = [ids_buf.clone(), counts_buf];
    let wg1 = hist.body.workgroup_size[0];
    run(
        &hist.body,
        [hist.launch.grid[0].div_ceil(wg1), 1, 1],
        &mut bufs1,
    )
    .unwrap_or_else(|e| panic!("hist failed: {e}"));
    counts_buf = bufs1.into_iter().nth(1).unwrap();

    // Stage 2: Prefix
    let mut bufs2 = [counts_buf, offsets_buf];
    let wg2 = prefix.body.workgroup_size[0];
    run(
        &prefix.body,
        [prefix.launch.grid[0].div_ceil(wg2), 1, 1],
        &mut bufs2,
    )
    .unwrap_or_else(|e| panic!("prefix failed: {e}"));
    offsets_buf = bufs2.into_iter().nth(1).unwrap();

    // Stage 3: Scatter
    let mut bufs3 = [ids_buf, offsets_buf, out_buf];
    let wg3 = scatter.body.workgroup_size[0];
    run(
        &scatter.body,
        [scatter.launch.grid[0].div_ceil(wg3), 1, 1],
        &mut bufs3,
    )
    .unwrap_or_else(|e| panic!("scatter failed: {e}"));
    out_buf = bufs3.into_iter().nth(2).unwrap();
    out_buf.to_i32s().unwrap()
}

/// SC-001 (POOT-1758): the multi-workgroup parallel `ExpertGroup` pipeline matches the CPU
/// `ExpertGrouping` reference bit-identically across sizes (`M in {512, 1024}` plus non-multiples
/// of the tile size) and expert counts (`E in {8, 64, 512}`), including empty buckets, single-expert
/// concentration, partial tiles, and out-of-range ids (`< 0`, `>= E`, `i32::MIN`, `i32::MAX`).
///
/// Mutation (observed red): perturb the per-tile exclusive offset in `expert_group_prefix` by adding
/// `+1` to `next_cur`; rows land shifted by one per tile and this test fails immediately.
#[test]
fn parallel_expert_group_matches_cpu_reference_across_edge_cases() {
    let make_ids = |rows: usize, experts: usize| -> Vec<i32> {
        (0..rows)
            .map(|r| match r {
                0 => -1,
                17 => experts as i32,
                129 => i32::MIN,
                257 => i32::MAX,
                // Leave every third expert empty so empty buckets are always exercised.
                _ => {
                    let raw = (r * 7 + 3) % experts;
                    let adjusted = if experts >= 3 && raw.is_multiple_of(3) {
                        (raw + 1) % experts
                    } else {
                        raw
                    };
                    adjusted as i32
                }
            })
            .collect()
    };

    for (rows, experts, block) in [
        (512, 8, 4),
        (512, 64, 16),
        (512, 255, 16),
        (512, 256, 16),
        (513, 8, 3),
        (700, 300, 16),
        (1024, 64, 32),
        (512, 511, 32),
        (512, 512, 32),
        (520, 8, 16),
    ] {
        let ids = make_ids(rows, experts);
        assert_eq!(
            run_group_parallel(&ids, experts, block),
            reference(&ids, experts, block),
            "parallel expert_group mismatch for M={rows}, E={experts}, block={block}"
        );
    }

    // All rows on one expert (concentrated bucket spanning multiple tiles).
    let single_expert = vec![3i32; 520];
    assert_eq!(
        run_group_parallel(&single_expert, 8, 16),
        reference(&single_expert, 8, 16),
        "single-expert concentration"
    );

    // Every id out of range.
    let all_bad: Vec<i32> = (0..520i32)
        .map(|r| if r % 2 == 0 { -(r + 1) } else { 8 + r })
        .collect();
    assert_eq!(
        run_group_parallel(&all_bad, 8, 16),
        reference(&all_bad, 8, 16),
        "all out-of-range ids"
    );
}

/// Parallel `ExpertGroup` at `(M = 10,240, E = 512, block = 32)` compiles cleanly to valid SPIR-V
/// (`spirv-val` for `vulkan1.2 --relax-block-layout` and `vulkan1.3`) and NVPTX PTX for all 3 stages.
#[test]
fn parallel_expert_group_compiles_for_spirv_and_nvptx() {
    poot_test_util::toolchain::require_tools(&["llc"]);
    if std::env::var_os("POOT_REQUIRE_PTX").is_none() {
        poot_test_util::toolchain::require_tools(&["spirv-val"]);
    }
    let has_spirv_val = std::process::Command::new("spirv-val")
        .arg("--version")
        .output()
        .is_ok();
    if !has_spirv_val {
        poot_test_util::skip_report("poot-kernelgen", &"spirv-val not on PATH");
    }
    let caps = poot_test_util::device_caps::wgpu_rdna3_igpu();
    let groups = 10_240usize.div_ceil(kg::EXPERT_GROUP_TILE_ROWS);
    assert!(groups >= 10, "expected >= 10 workgroups, got {groups}");
    let stages = [
        ("hist", kg::ExpertGroupStage::Histogram { groups }),
        ("prefix", kg::ExpertGroupStage::Prefix),
        ("scatter", kg::ExpertGroupStage::Scatter { groups }),
    ];
    let dir = std::env::temp_dir().join("poot-kernelgen-expert-group-parallel");
    std::fs::create_dir_all(&dir).unwrap();
    for (name, stage) in stages {
        let generated = kg::generate(
            &kg::KernelRequest::ExpertGroup(kg::ExpertGroupSpec {
                experts: 512,
                block: 32,
                stage,
            }),
            &caps,
            &limits(),
        )
        .unwrap();
        generated.body.verify().unwrap();
        let spv_path =
            poot_codegen::artifact_path(&dir, name, poot_codegen::CodegenTarget::SpirvVulkan);
        poot_codegen::compile(
            &generated.body,
            poot_codegen::CodegenTarget::SpirvVulkan,
            &spv_path,
        )
        .unwrap_or_else(|e| panic!("{name} SPIR-V compile failed: {e}"));
        if has_spirv_val {
            for args in [
                ["--target-env", "vulkan1.2", "--relax-block-layout"].as_slice(),
                ["--target-env", "vulkan1.3"].as_slice(),
            ] {
                let v = std::process::Command::new("spirv-val")
                    .args(args)
                    .arg(&spv_path)
                    .output()
                    .unwrap();
                assert!(
                    v.status.success(),
                    "{name} spirv-val ({args:?}) failed:\n{}",
                    String::from_utf8_lossy(&v.stderr)
                );
            }
        }
        let ptx_path = poot_codegen::artifact_path(&dir, name, poot_codegen::CodegenTarget::Nvptx);
        poot_codegen::compile(
            &generated.body,
            poot_codegen::CodegenTarget::Nvptx,
            &ptx_path,
        )
        .unwrap_or_else(|e| panic!("{name} NVPTX compile failed: {e}"));
    }
}

/// Every row of the grouped contraction is its own expert's product, written in row order, and a row with an
/// invalid id is NaN: the grouping neither drops a row, nor stores a padding position, nor gives a row another
/// expert's weight.
///
/// Mutation (observed red): store each grouped position at its position instead of the row it holds (`row` left
/// unmapped in `emit_stores` in `contraction/tiled.rs`); rows land out of order, padding overwrites rows and `row 0` differs.
#[test]
fn a_grouped_contraction_writes_each_rows_own_product_and_an_invalid_id_stays_a_nan_row() {
    let ids: Vec<i32> = (0..30)
        .map(|r| match r {
            3 => -1,
            11 => EXPERTS as i32,
            25 => i32::MAX,
            _ => (r * 5 + 1) % EXPERTS as i32,
        })
        .collect();
    let x: Vec<f32> = (0..ids.len() * K)
        .map(|i| ((i * 7) % 13) as f32 - 6.0)
        .collect();
    let got = run_grouped(&x, &ids);
    let w = weights();
    for (row, &id) in ids.iter().enumerate() {
        for col in 0..N {
            let value = got[row * N + col];
            match usize::try_from(id).ok().filter(|&e| e < EXPERTS) {
                Some(expert) => {
                    let want: f32 = (0..K)
                        .map(|k| x[row * K + k] * w[(expert * K + k) * N + col])
                        .sum();
                    assert_eq!(value, want, "row {row} (id {id}) col {col}");
                }
                None => assert!(value.is_nan(), "row {row} (id {id}) col {col}: {value}"),
            }
        }
    }
}
