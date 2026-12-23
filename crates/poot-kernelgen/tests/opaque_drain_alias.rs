//! POOT-1780 / POOT-1781: 1-fragment-per-wave aliased `FragmentLayout::Opaque` accumulator drain.
//!
//! Covers:
//! - SC-001: every `Opaque` tiled and sibling-tiled contraction aliases accumulator drain scratch onto
//!   `SHARED_POOL_ARRAY` (`Ty::U32`) with at most `owners * 256` u32 words (`8,192` B for `8` waves),
//!   yielding `23,040` B on `2x4x1x2r4d64`, `20,480` B on `4x2x2x4r4d32`, and `15,360` B on
//!   `4x2x2x2r4d32`, matching `FragmentLayout::Declared` byte-for-byte whenever `staged >= owners * 1024`.
//! - SC-002: multi-fragment `Opaque` drain (`1x2`, `2x2`, `2x4`, `4x2`) across `DenseTiled`,
//!   `PackedContraction` (`Blocks` and `Indexed`), and `SiblingTiled` passes `poot-kernel-ir::interp`,
//!   `spirv-val` (`vulkan1.2` and `vulkan1.3`), and live raw Vulkan under `POOT_VULKAN_VALIDATION=1`.

use std::path::PathBuf;

use poot_codegen::{
    CodegenTarget, artifact_path, compile as codegen_compile, compile_kernel, kernel_handle,
};
use poot_eval::round_to_fragment;
use poot_graph_ir::{ExpertGrouping, FragmentDtype, OperandPrecision};
use poot_kernel_ir::interp::{Buffer as InterpBuffer, run as interp_run};
use poot_kernel_ir::{BlockId, Body, Rvalue, Statement, Terminator, Ty};
use poot_kernelgen::{
    BodyLimits, BodyUse, ContractionSpec, DenseTiledContraction, DenseTiledWeight, FragmentTile,
    KernelRequest, PackedContraction, PackedRows, RegisterTiling, RunLength, Schedule,
    SiblingTiledSpec, SiblingTiledWeights, StagePipeline, TileSize, generate,
};
use poot_quant::{PackedPayload, WeightFormat};
use poot_runtime_common::BufferRole;
use poot_target::{AmdArch, Backend, BufferStorage, FragmentLayout, LaneMap};
use poot_test_util::device_caps::{default_caps_for, vulkan_rdna3_igpu};

const LIMITS: BodyLimits = BodyLimits {
    max_instructions: std::num::NonZeroUsize::new(1 << 23).unwrap(),
    max_locals: std::num::NonZeroUsize::new(1 << 19).unwrap(),
};

fn work_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join("poot-kernelgen-test").join(name);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn fill_f32(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (((s >> 40) as f32) / (1u64 << 23) as f32 - 1.0) * scale
        })
        .collect()
}

fn pack_bf16_words(vals: &[f32]) -> Vec<u32> {
    assert_eq!(vals.len() % 2, 0);
    vals.as_chunks::<2>()
        .0
        .iter()
        .map(|&[lo, hi]| {
            let lo = u32::from(poot_tensor::float::f32_to_bf16(lo));
            let hi = u32::from(poot_tensor::float::f32_to_bf16(hi));
            lo | (hi << 16)
        })
        .collect()
}

fn encode_f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn encode_u32_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn encode_i32_bytes(words: &[i32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn decode_f32_bytes(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

fn fragment_schedule(
    waves_m: u32,
    waves_n: u32,
    rows: u32,
    cols: u32,
    depth: u32,
    k: usize,
    layout: FragmentLayout,
) -> Schedule {
    Schedule::FragmentTiled {
        waves_m: TileSize::new(waves_m).unwrap(),
        waves_n: TileSize::new(waves_n).unwrap(),
        tile: FragmentTile {
            dtype: FragmentDtype::F16,
            layout,
            rows,
            cols,
        },
        run: RunLength::dividing(k),
        depth,
        pipeline: StagePipeline::Single,
    }
}

fn host_matmul_nk_f16(m: usize, n: usize, k: usize, act: &[f32], w: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut acc = 0.0f64;
            for kk in 0..k {
                let a = f64::from(round_to_fragment(FragmentDtype::F16, act[r * k + kk]));
                let b = f64::from(round_to_fragment(FragmentDtype::F16, w[c * k + kk]));
                acc += a * b;
            }
            out[r * n + c] = acc as f32;
        }
    }
    out
}

fn assert_tier2_close(label: &str, got: &[f32], want: &[f32], abs_tol: f32, rel_tol: f32) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        if w.is_nan() {
            assert!(g.is_nan(), "{label}[{i}]: expected NaN, got {g}");
            continue;
        }
        assert!(g.is_finite(), "{label}[{i}]: non-finite got={g} want={w}");
        let diff = (g - w).abs();
        let bound = abs_tol + rel_tol * w.abs();
        assert!(
            diff <= bound,
            "{label}[{i}]: got={g} want={w} diff={diff} > bound={bound}"
        );
    }
}

/// Build an expert grouping buffer `[order.., tile_experts..]` for `ids` with `experts` valid experts.
fn build_grouping(ids: &[i32], experts: usize, block: usize) -> Vec<i32> {
    let layout = ExpertGrouping {
        rows: ids.len(),
        experts,
        block,
    };
    let bucket = |id: i32| {
        if (0..experts as i32).contains(&id) {
            id as usize
        } else {
            experts
        }
    };
    let (mut order, mut tiles) = (Vec::new(), Vec::new());
    for b in 0..=experts {
        let rows: Vec<i32> = (0..ids.len())
            .filter(|&r| bucket(ids[r]) == b)
            .map(|r| r as i32)
            .collect();
        for chunk in rows.chunks(block) {
            order.extend_from_slice(chunk);
            order.resize(order.len() + block - chunk.len(), ids.len() as i32);
            tiles.push(b as i32);
        }
    }
    order.resize(layout.positions(), ids.len() as i32);
    tiles.resize(layout.tiles(), experts as i32);
    order.extend(tiles);
    order
}

/// Assert that an `Opaque` contraction body drains exactly `expected_frags` fragments one per wave at a time
/// into `SHARED_POOL_ARRAY` (array `0`) with a `PRE_DRAIN` barrier, store-to-read barriers, and inter-fragment
/// WAR barriers between consecutive fragments (omitting any trailing barrier after the last fragment).
fn assert_opaque_drain_cfg(label: &str, body: &Body, expected_frags: usize) {
    let store_blocks: Vec<usize> = body
        .blocks
        .iter()
        .enumerate()
        .filter_map(|(idx, bb)| {
            let stores = bb
                .statements
                .iter()
                .filter(|s| {
                    matches!(
                        s,
                        Statement::WmmaStoreLds {
                            array: 0,
                            stride: 16,
                            ..
                        }
                    )
                })
                .count();
            if stores > 0 {
                assert_eq!(
                    stores, 1,
                    "{label}: block {idx} must emit exactly 1 WmmaStoreLds per fragment, got {stores}"
                );
                Some(idx)
            } else {
                None
            }
        })
        .collect();
    assert_eq!(
        store_blocks.len(),
        expected_frags,
        "{label}: expected {expected_frags} per-fragment store blocks, got {}",
        store_blocks.len()
    );

    let first_store = store_blocks[0];
    assert!(first_store > 0, "{label}: missing PRE_DRAIN block");
    assert_eq!(
        body.blocks[first_store - 1].terminator,
        Terminator::Barrier {
            target: BlockId {
                index: first_store as u32
            },
        },
        "{label}: PRE_DRAIN block must end with Barrier targeting first WmmaStoreLds block"
    );

    for (f, &store_bb) in store_blocks.iter().enumerate() {
        let read_bb = store_bb + 1;
        let next_bb = read_bb + 1;
        assert_eq!(
            body.blocks[store_bb].terminator,
            Terminator::Barrier {
                target: BlockId {
                    index: read_bb as u32
                },
            },
            "{label}: fragment {f} store block must end with Barrier targeting read block"
        );
        let reads = body.blocks[read_bb]
            .statements
            .iter()
            .filter(|s| {
                matches!(
                    s,
                    Statement::Assign(_, Rvalue::WorkgroupLocalRead { array: 0, .. })
                )
            })
            .count();
        let bitcasts = body.blocks[read_bb]
            .statements
            .iter()
            .filter(|s| matches!(s, Statement::Assign(_, Rvalue::Bitcast { to: Ty::F32, .. })))
            .count();
        assert_eq!(
            reads, 8,
            "{label}: fragment {f} read block must read 8 words"
        );
        assert_eq!(
            bitcasts, 8,
            "{label}: fragment {f} read block must bitcast 8 words to f32"
        );
        if f + 1 < expected_frags {
            assert_eq!(
                store_blocks[f + 1],
                next_bb,
                "{label}: fragment {} store block must immediately follow fragment {f} read block",
                f + 1
            );
            assert_eq!(
                body.blocks[read_bb].terminator,
                Terminator::Barrier {
                    target: BlockId {
                        index: next_bb as u32
                    },
                },
                "{label}: fragment {f} read block must end with Barrier before next WmmaStoreLds (WAR)"
            );
        } else {
            assert_eq!(
                body.blocks[read_bb].terminator,
                Terminator::Goto {
                    target: BlockId {
                        index: next_bb as u32
                    },
                },
                "{label}: final fragment read block must Goto stores directly without trailing barrier"
            );
        }
    }
}

fn validate_spirv(dir: &std::path::Path, label: &str, body: &Body) {
    let have = |tool: &str| {
        std::process::Command::new(tool)
            .arg("--version")
            .output()
            .is_ok()
    };
    if !have("llc") || !have("spirv-val") {
        return;
    }
    let out = artifact_path(dir, label, CodegenTarget::SpirvVulkan);
    codegen_compile(body, CodegenTarget::SpirvVulkan, &out)
        .unwrap_or_else(|e| panic!("{label}: SpirvVulkan codegen failed: {e:?}"));
    for env in ["vulkan1.2", "vulkan1.3"] {
        let v = std::process::Command::new("spirv-val")
            .args(["--target-env", env, "--relax-block-layout"])
            .arg(&out)
            .output()
            .unwrap();
        assert!(
            v.status.success(),
            "{label} ({env}) spirv-val failed:\n{}",
            String::from_utf8_lossy(&v.stderr)
        );
    }
}

/// SC-001 (POOT-1780 / POOT-1781): exact LDS byte counts (`23,040` B on `2x4x1x2r4d64`, `20,480` B on
/// `4x2x2x4r4d32`, `15,360` B on `4x2x2x2r4d32`), single `Ty::U32` `workgroup_locals`, `owners * 256` u32
/// word floor when staged bytes are smaller, byte-for-byte parity with `FragmentLayout::Declared`, and
/// barrier-sound per-fragment drain CFG across `DenseTiled`, `PackedContraction` (`Blocks` and `Indexed`),
/// and `SiblingTiled`.
#[test]
fn sc001_opaque_drain_aliases_lds_to_declared_footprint() {
    let vk_caps = vulkan_rdna3_igpu();
    let rocm_caps = default_caps_for(Backend::AmdGcn(AmdArch::gfx1151()));

    // Target schedules from POOT-1780 SC-001 plus 4x2x2x4r4d64 and a tiny staged tile (2x2x1x1r4d16)
    // where drain scratch (4,096 B) exceeds staged operand storage (3,072 B).
    let cases = [
        (
            "2x4x1x2r4d64",
            2u32,
            4u32,
            1u32,
            2u32,
            64u32,
            23_040u64,
            true,
        ),
        ("4x2x2x4r4d32", 4, 2, 2, 4, 32, 20_480, true),
        ("4x2x2x2r4d32", 4, 2, 2, 2, 32, 15_360, true),
        ("4x2x2x4r4d64", 4, 2, 2, 4, 64, 36_864, true),
        ("2x2x1x1r4d16", 2, 2, 1, 1, 16, 4_096, false),
    ];

    for (label, wm, wn, fr, fc, depth, want_lds, matches_declared) in cases {
        let k = 256usize;
        let m = 128usize;
        let n = 128usize;
        let opaque_sched = fragment_schedule(wm, wn, fr, fc, depth, k, FragmentLayout::Opaque);
        let declared_sched = fragment_schedule(
            wm,
            wn,
            fr,
            fc,
            depth,
            k,
            FragmentLayout::Declared(LaneMap::Rdna3),
        );
        let tiling = RegisterTiling::of(opaque_sched).unwrap();
        let (em, en) = tiling.output_tile();
        let tiles = m.div_ceil(em) * n.div_ceil(en);
        let grid = [(tiles * tiling.workgroup_lanes()) as u32, 1, 1];

        let check_pair = |kind: &str, opaque_req: KernelRequest, declared_req: KernelRequest| {
            let op_generated = generate(&opaque_req, &vk_caps, &LIMITS)
                .unwrap_or_else(|e| panic!("{label} {kind} opaque generate: {e}"));
            op_generated.body.verify().expect("opaque body verifies");
            assert_eq!(
                op_generated.body.workgroup_locals.len(),
                1,
                "{label} {kind}: Opaque must declare a single SHARED_POOL_ARRAY"
            );
            assert_eq!(
                op_generated.body.workgroup_locals[0].elem_ty,
                Ty::U32,
                "{label} {kind}: SHARED_POOL_ARRAY must be Ty::U32"
            );
            assert_eq!(
                u64::from(op_generated.body.workgroup_locals[0].len) * 4,
                want_lds,
                "{label} {kind}: unexpected Opaque LDS bytes"
            );
            let op_use = BodyUse::measure(&op_generated.body).unwrap();
            assert_eq!(op_use.lds_bytes, want_lds, "{label} {kind}: BodyUse LDS");
            assert_opaque_drain_cfg(
                &format!("{label}_{kind}"),
                &op_generated.body,
                (fr * fc) as usize,
            );

            let dec_generated = generate(&declared_req, &rocm_caps, &LIMITS)
                .unwrap_or_else(|e| panic!("{label} {kind} declared generate: {e}"));
            dec_generated.body.verify().expect("declared body verifies");
            assert_eq!(
                dec_generated.body.workgroup_locals.len(),
                2,
                "{label} {kind}: Declared must keep separate A and B workgroup_locals"
            );
            let dec_use = BodyUse::measure(&dec_generated.body).unwrap();
            if matches_declared {
                assert_eq!(
                    op_use.lds_bytes, dec_use.lds_bytes,
                    "{label} {kind}: Opaque LDS must match Declared byte-for-byte"
                );
            }
            let dec_stores: usize = dec_generated
                .body
                .blocks
                .iter()
                .flat_map(|bb| &bb.statements)
                .filter(|s| matches!(s, Statement::WmmaStoreLds { .. }))
                .count();
            assert_eq!(
                dec_stores, 0,
                "{label} {kind}: Declared must emit zero WmmaStoreLds"
            );
        };

        // 1. DenseTiled
        let make_dense = |schedule| {
            KernelRequest::Contraction(ContractionSpec::DenseTiled(DenseTiledContraction {
                weight: DenseTiledWeight::Nk(BufferStorage::f32()),
                schedule,
                epilogue: None,
                grid,
                meta: vec![k as u32, n as u32, m as u32, tiles as u32, 0],
                precision: OperandPrecision::Narrow(FragmentDtype::F16),
                activation_stored: None,
            }))
        };
        check_pair(
            "dense",
            make_dense(opaque_sched),
            make_dense(declared_sched),
        );

        // 2. PackedContraction Blocks (Q8_0)
        let make_packed_blocks = |schedule| {
            KernelRequest::Contraction(ContractionSpec::Packed(PackedContraction {
                format: WeightFormat::Q8_0,
                rows: PackedRows::Blocks,
                schedule,
                epilogue: None,
                grid,
                meta: vec![k as u32, n as u32, m as u32, tiles as u32, 0],
                precision: OperandPrecision::Narrow(FragmentDtype::F16),
                activation_stored: None,
                broadcast_activation: false,
                prologue: None,
            }))
        };
        check_pair(
            "packed_blocks",
            make_packed_blocks(opaque_sched),
            make_packed_blocks(declared_sched),
        );

        // 3. PackedContraction Indexed (Q6_K)
        let experts = 4usize;
        let grp = ExpertGrouping {
            rows: m,
            experts,
            block: em,
        };
        let grp_tiles = grp.positions().div_ceil(em) * n.div_ceil(en);
        let grp_grid = [(grp_tiles * tiling.workgroup_lanes()) as u32, 1, 1];
        let payload = poot_quant::test_support::packed::prescribed_scale_payload(
            WeightFormat::Q6_K,
            [n, k],
            7,
        );
        let slab_words = payload
            .weight()
            .sources()
            .iter()
            .map(|&role| payload.weight().slab_words(role) as u32)
            .collect::<Vec<_>>();
        let mut idx_meta = vec![
            k as u32,
            n as u32,
            grp.positions() as u32,
            grp_tiles as u32,
            0,
            experts as u32,
        ];
        idx_meta.extend_from_slice(&slab_words);
        let make_packed_indexed = |schedule| {
            KernelRequest::Contraction(ContractionSpec::Packed(PackedContraction {
                format: WeightFormat::Q6_K,
                rows: PackedRows::Indexed,
                schedule,
                epilogue: None,
                grid: grp_grid,
                meta: idx_meta.clone(),
                precision: OperandPrecision::Narrow(FragmentDtype::F16),
                activation_stored: None,
                broadcast_activation: false,
                prologue: None,
            }))
        };
        check_pair(
            "packed_indexed",
            make_packed_indexed(opaque_sched),
            make_packed_indexed(declared_sched),
        );

        // 4. SiblingTiled (Dense F32)
        let sib_ns = vec![n, 32usize];
        let sib_tiles = m.div_ceil(em) * sib_ns.iter().map(|&ns| ns.div_ceil(en)).sum::<usize>();
        let sib_grid = [(sib_tiles * tiling.workgroup_lanes()) as u32, 1, 1];
        let make_sibling = |schedule| {
            KernelRequest::Contraction(ContractionSpec::SiblingTiled(SiblingTiledSpec {
                weights: SiblingTiledWeights::Dense(BufferStorage::f32()),
                schedule,
                k,
                m_rows: m,
                ns: sib_ns.clone(),
                epilogues: vec![None, None],
                combined: None,
                precision: OperandPrecision::Narrow(FragmentDtype::F16),
                activation_stored: None,
                grid: sib_grid,
                meta: vec![k as u32, m as u32, sib_tiles as u32, 0, sib_tiles as u32],
            }))
        };
        check_pair(
            "sibling_tiled",
            make_sibling(opaque_sched),
            make_sibling(declared_sched),
        );
    }
}

/// SC-002 (model-free): `poot-kernel-ir::interp` parity and `spirv-val` (`vulkan1.2` + `vulkan1.3`) across
/// multi-fragment `Opaque` schedules (`1x2`, `2x2`, `2x4`, `4x2`) for `DenseTiled`, `PackedContraction`
/// (`Blocks` and `Indexed`), and `SiblingTiled`.
#[test]
fn sc002_opaque_per_fragment_drain_interp_and_spirv_val() {
    let caps = vulkan_rdna3_igpu();
    let dir = work_dir("opaque_drain_alias_spirv");

    // 1. DenseTiled across 1x2, 2x2, 2x4, and 4x2 fragments per wave (Nk F32, Nk Bf16Packed, Kn F32).
    let dense_cases = [
        (
            "dense_2x4_1x2_d64_nk_f32",
            2u32,
            4u32,
            1u32,
            2u32,
            64u32,
            32usize,
            128usize,
            64usize,
            DenseTiledWeight::Nk(BufferStorage::f32()),
        ),
        (
            "dense_4x2_2x2_d32_nk_bf16",
            4,
            2,
            2,
            2,
            32,
            128,
            64,
            64,
            DenseTiledWeight::Nk(BufferStorage::bf16_packed()),
        ),
        (
            "dense_4x2_2x4_d32_nk_f32",
            4,
            2,
            2,
            4,
            32,
            128,
            128,
            64,
            DenseTiledWeight::Nk(BufferStorage::f32()),
        ),
        (
            "dense_2x2_4x2_d32_kn_f32",
            2,
            2,
            4,
            2,
            32,
            128,
            64,
            64,
            DenseTiledWeight::KnF32,
        ),
    ];
    for (label, wm, wn, fr, fc, depth, m, n, k, weight) in dense_cases {
        let sched = fragment_schedule(wm, wn, fr, fc, depth, k, FragmentLayout::Opaque);
        let tiling = RegisterTiling::of(sched).unwrap();
        let (em, en) = tiling.output_tile();
        let tiles = m.div_ceil(em) * n.div_ceil(en);
        let meta = vec![k as u32, n as u32, m as u32, tiles as u32, 0];
        let req = KernelRequest::Contraction(ContractionSpec::DenseTiled(DenseTiledContraction {
            weight,
            schedule: sched,
            epilogue: None,
            grid: [(tiles * tiling.workgroup_lanes()) as u32, 1, 1],
            meta: meta.clone(),
            precision: OperandPrecision::Narrow(FragmentDtype::F16),
            activation_stored: None,
        }));
        let generated = generate(&req, &caps, &LIMITS).unwrap_or_else(|e| panic!("{label}: {e}"));
        generated.body.verify().unwrap();
        assert_opaque_drain_cfg(label, &generated.body, (fr * fc) as usize);
        validate_spirv(&dir, label, &generated.body);

        let act = fill_f32(m * k, 17 + fr as u64, 0.5);
        let w_raw = fill_f32(n * k, 31 + fc as u64, 0.4);
        let (w_buf, w_ref) = match weight {
            DenseTiledWeight::Nk(st) if st == BufferStorage::bf16_packed() => {
                let words = pack_bf16_words(&w_raw);
                let dec: Vec<f32> = w_raw
                    .iter()
                    .map(|&v| poot_tensor::float::bf16_to_f32(poot_tensor::float::f32_to_bf16(v)))
                    .collect();
                (InterpBuffer::from_u32s(&words), dec)
            }
            DenseTiledWeight::KnF32 => {
                let mut kn = vec![0.0f32; k * n];
                for c in 0..n {
                    for kk in 0..k {
                        kn[kk * n + c] = w_raw[c * k + kk];
                    }
                }
                (InterpBuffer::from_f32s(&kn), w_raw)
            }
            DenseTiledWeight::Nk(_) => (InterpBuffer::from_f32s(&w_raw), w_raw),
        };
        let want = host_matmul_nk_f16(m, n, k, &act, &w_ref);
        let mut args = vec![
            InterpBuffer::from_f32s(&act),
            w_buf,
            InterpBuffer::from_u32s(&meta),
            InterpBuffer::from_f32s(&vec![-999.0; m * n]),
        ];
        interp_run(&generated.body, [tiles as u32, 1, 1], &mut args)
            .unwrap_or_else(|e| panic!("{label}: interp failed: {e}"));
        let got = args[3].to_f32s().unwrap();
        assert_tier2_close(label, &got, &want, 1e-3, 1e-3);
    }

    // 2. PackedContraction Blocks: Q6_K (2x4x1x2r4d64) and Q8_0 (4x2x2x4r4d32).
    for (label, fmt, wm, wn, fr, fc, depth, m, n, k) in [
        (
            "packed_blocks_q6k_2x4_1x2_d64",
            WeightFormat::Q6_K,
            2u32,
            4u32,
            1u32,
            2u32,
            64u32,
            32usize,
            128usize,
            256usize,
        ),
        (
            "packed_blocks_q80_4x2_2x4_d32",
            WeightFormat::Q8_0,
            4,
            2,
            2,
            4,
            32,
            128,
            128,
            64,
        ),
    ] {
        let sched = fragment_schedule(wm, wn, fr, fc, depth, k, FragmentLayout::Opaque);
        let tiling = RegisterTiling::of(sched).unwrap();
        let (em, en) = tiling.output_tile();
        let tiles = m.div_ceil(em) * n.div_ceil(en);
        let meta = vec![k as u32, n as u32, m as u32, tiles as u32, 0];
        let req = KernelRequest::Contraction(ContractionSpec::Packed(PackedContraction {
            format: fmt,
            rows: PackedRows::Blocks,
            schedule: sched,
            epilogue: None,
            grid: [(tiles * tiling.workgroup_lanes()) as u32, 1, 1],
            meta: meta.clone(),
            precision: OperandPrecision::Narrow(FragmentDtype::F16),
            activation_stored: None,
            broadcast_activation: false,
            prologue: None,
        }));
        let generated = generate(&req, &caps, &LIMITS).unwrap_or_else(|e| panic!("{label}: {e}"));
        generated.body.verify().unwrap();
        assert_opaque_drain_cfg(label, &generated.body, (fr * fc) as usize);
        validate_spirv(&dir, label, &generated.body);

        let act = fill_f32(m * k, 41, 0.5);
        let payload: PackedPayload =
            poot_quant::test_support::packed::prescribed_scale_payload(fmt, [n, k], 77);
        let mut deq = vec![0.0f32; n * k];
        for row in 0..n {
            payload
                .decode_row(row, &mut deq[row * k..(row + 1) * k])
                .unwrap();
        }
        let want = host_matmul_nk_f16(m, n, k, &act, &deq);
        let mut args = vec![InterpBuffer::from_f32s(&act)];
        for role in payload.weight().sources() {
            let words = poot_quant::packed_source_words(payload.bytes(role));
            args.push(InterpBuffer::from_u32s(&words));
        }
        args.push(InterpBuffer::from_u32s(&meta));
        args.push(InterpBuffer::from_f32s(&vec![-999.0; m * n]));
        interp_run(&generated.body, [tiles as u32, 1, 1], &mut args)
            .unwrap_or_else(|e| panic!("{label}: interp failed: {e}"));
        let got = args.last().unwrap().to_f32s().unwrap();
        assert_tier2_close(label, &got, &want, 2e-3, 1e-3);
    }

    // 3. PackedContraction Indexed: Q6_K (2x4x1x2r4d64) with ragged expert buckets + invalid expert IDs.
    {
        let label = "packed_indexed_q6k_2x4_1x2_d64";
        let fmt = WeightFormat::Q6_K;
        let (experts, m, n, k) = (4usize, 38usize, 128usize, 256usize);
        let sched = fragment_schedule(2, 4, 1, 2, 64, k, FragmentLayout::Opaque);
        let tiling = RegisterTiling::of(sched).unwrap();
        let (em, en) = tiling.output_tile();
        assert_eq!((em, en), (32, 128));
        // Ragged buckets: expert 0 gets 34 rows (> 1 tile), expert 1 gets 0 rows, expert 2 gets 1 row,
        // expert 3 gets 1 row, plus 2 invalid expert IDs (-1 and 4 -> NaN).
        let mut ids = vec![0i32; 34];
        ids.extend([2, 3, -1, 4]);
        assert_eq!(ids.len(), m);
        let groups = build_grouping(&ids, experts, em);
        let grp = ExpertGrouping {
            rows: m,
            experts,
            block: em,
        };
        let tiles = grp.positions().div_ceil(em) * n.div_ceil(en);

        let payloads: Vec<PackedPayload> = (0..experts)
            .map(|e| {
                poot_quant::test_support::packed::prescribed_scale_payload(
                    fmt,
                    [n, k],
                    100 + e as u64 * 19,
                )
            })
            .collect();
        let desc = payloads[0].weight();
        let mut slab_words_meta = Vec::new();
        let mut stacked_sources: Vec<Vec<u32>> = Vec::new();
        for role in desc.sources() {
            let sw = desc.slab_words(role);
            slab_words_meta.push(sw as u32);
            let mut stacked = vec![0u32; experts * sw + 1];
            for (e, pl) in payloads.iter().enumerate() {
                let words = poot_quant::packed_source_words(pl.bytes(role));
                let payload_words = &words[..words.len() - 1];
                stacked[e * sw..e * sw + payload_words.len()].copy_from_slice(payload_words);
            }
            stacked_sources.push(stacked);
        }
        let mut meta = vec![
            k as u32,
            n as u32,
            grp.positions() as u32,
            tiles as u32,
            0,
            experts as u32,
        ];
        meta.extend_from_slice(&slab_words_meta);

        let req = KernelRequest::Contraction(ContractionSpec::Packed(PackedContraction {
            format: fmt,
            rows: PackedRows::Indexed,
            schedule: sched,
            epilogue: None,
            grid: [(tiles * tiling.workgroup_lanes()) as u32, 1, 1],
            meta: meta.clone(),
            precision: OperandPrecision::Narrow(FragmentDtype::F16),
            activation_stored: None,
            broadcast_activation: false,
            prologue: None,
        }));
        let generated = generate(&req, &caps, &LIMITS).unwrap_or_else(|e| panic!("{label}: {e}"));
        generated.body.verify().unwrap();
        assert_eq!(BodyUse::measure(&generated.body).unwrap().lds_bytes, 23_040);
        assert_opaque_drain_cfg(label, &generated.body, 2);
        validate_spirv(&dir, label, &generated.body);

        let act = fill_f32(m * k, 53, 0.4);
        let mut deq_experts = Vec::with_capacity(experts);
        for pl in &payloads {
            let mut deq = vec![0.0f32; n * k];
            for row in 0..n {
                pl.decode_row(row, &mut deq[row * k..(row + 1) * k])
                    .unwrap();
            }
            deq_experts.push(deq);
        }
        let mut want = vec![0.0f32; m * n];
        for r in 0..m {
            let id = ids[r];
            if !(0..experts as i32).contains(&id) {
                want[r * n..(r + 1) * n].fill(f32::NAN);
            } else {
                let row_want = host_matmul_nk_f16(
                    1,
                    n,
                    k,
                    &act[r * k..(r + 1) * k],
                    &deq_experts[id as usize],
                );
                want[r * n..(r + 1) * n].copy_from_slice(&row_want);
            }
        }

        // Param order: [activation, groups, sources.., metadata, out].
        let mut args = vec![
            InterpBuffer::from_f32s(&act),
            InterpBuffer::from_i32s(&groups),
        ];
        for src in &stacked_sources {
            args.push(InterpBuffer::from_u32s(src));
        }
        args.push(InterpBuffer::from_u32s(&meta));
        args.push(InterpBuffer::from_f32s(&vec![-999.0; m * n]));
        interp_run(&generated.body, [tiles as u32, 1, 1], &mut args)
            .unwrap_or_else(|e| panic!("{label}: interp failed: {e}"));
        let got = args.last().unwrap().to_f32s().unwrap();
        assert_tier2_close(label, &got, &want, 2e-3, 1e-3);
    }

    // 4. SiblingTiled: Dense F32 (4x2x2x2r4d32 -> 15,360 B) and Packed Q8_0 (4x2x2x4r4d32 -> 20,480 B).
    for (label, weights, wm, wn, fr, fc, depth, want_lds, ns) in [
        (
            "sibling_dense_4x2_2x2_d32",
            SiblingTiledWeights::Dense(BufferStorage::f32()),
            4u32,
            2u32,
            2u32,
            2u32,
            32u32,
            15_360u64,
            vec![70usize, 20usize],
        ),
        (
            "sibling_q80_4x2_2x4_d32",
            SiblingTiledWeights::Packed(WeightFormat::Q8_0),
            4,
            2,
            2,
            4,
            32,
            20_480,
            vec![132usize, 36usize],
        ),
    ] {
        let (m, k) = (128usize, 64usize);
        let sched = fragment_schedule(wm, wn, fr, fc, depth, k, FragmentLayout::Opaque);
        let tiling = RegisterTiling::of(sched).unwrap();
        let (em, en) = tiling.output_tile();
        let tiles = m.div_ceil(em) * ns.iter().map(|&n_s| n_s.div_ceil(en)).sum::<usize>();
        let meta = vec![k as u32, m as u32, tiles as u32, 0, tiles as u32];
        let spec = SiblingTiledSpec {
            weights,
            schedule: sched,
            k,
            m_rows: m,
            ns: ns.clone(),
            epilogues: vec![None; ns.len()],
            combined: None,
            precision: OperandPrecision::Narrow(FragmentDtype::F16),
            activation_stored: None,
            grid: [(tiles * tiling.workgroup_lanes()) as u32, 1, 1],
            meta: meta.clone(),
        };
        let generated = generate(
            &KernelRequest::Contraction(ContractionSpec::SiblingTiled(spec)),
            &caps,
            &LIMITS,
        )
        .unwrap_or_else(|e| panic!("{label}: {e}"));
        generated.body.verify().unwrap();
        assert_eq!(
            BodyUse::measure(&generated.body).unwrap().lds_bytes,
            want_lds
        );
        assert_opaque_drain_cfg(label, &generated.body, (fr * fc) as usize);
        validate_spirv(&dir, label, &generated.body);

        let act = fill_f32(m * k, 83, 0.5);
        let mut args = vec![InterpBuffer::from_f32s(&act)];
        let mut expected = Vec::new();
        for (s, &n_s) in ns.iter().enumerate() {
            match weights {
                SiblingTiledWeights::Dense(_) => {
                    let w = fill_f32(n_s * k, 200 + s as u64 * 17, 0.4);
                    args.push(InterpBuffer::from_f32s(&w));
                    expected.push(host_matmul_nk_f16(m, n_s, k, &act, &w));
                }
                SiblingTiledWeights::Packed(fmt) => {
                    let pl = poot_quant::test_support::packed::prescribed_scale_payload(
                        fmt,
                        [n_s, k],
                        300 + s as u64 * 17,
                    );
                    for role in pl.weight().sources() {
                        let words = poot_quant::packed_source_words(pl.bytes(role));
                        args.push(InterpBuffer::from_u32s(&words));
                    }
                    let mut deq = vec![0.0f32; n_s * k];
                    for row in 0..n_s {
                        pl.decode_row(row, &mut deq[row * k..(row + 1) * k])
                            .unwrap();
                    }
                    expected.push(host_matmul_nk_f16(m, n_s, k, &act, &deq));
                }
                SiblingTiledWeights::PackedIndexed { .. } => unreachable!(),
            }
        }
        args.push(InterpBuffer::from_u32s(&meta));
        let side_start = args.len();
        for &n_s in &ns[1..] {
            args.push(InterpBuffer::from_f32s(&vec![-999.0; m * n_s]));
        }
        let primary_idx = args.len();
        args.push(InterpBuffer::from_f32s(&vec![-999.0; m * ns[0]]));

        interp_run(&generated.body, [tiles as u32, 1, 1], &mut args)
            .unwrap_or_else(|e| panic!("{label}: interp failed: {e}"));

        let got0 = args[primary_idx].to_f32s().unwrap();
        assert_tier2_close(&format!("{label}[0]"), &got0, &expected[0], 2e-3, 1e-3);
        for s in 1..ns.len() {
            let gots = args[side_start + s - 1].to_f32s().unwrap();
            assert_tier2_close(&format!("{label}[{s}]"), &gots, &expected[s], 2e-3, 1e-3);
        }
    }
}

/// SC-002 (live raw Vulkan under `POOT_VULKAN_VALIDATION=1`): multi-fragment `Opaque` contractions
/// (`1x2`, `2x2`, `2x4`, `4x2`) across `DenseTiled`, `PackedContraction` (`Blocks` and `Indexed`), and
/// `SiblingTiled` execute with 0 Khronos VVL warnings/errors and Tier2 parity against the host oracle.
#[test]
fn sc002_opaque_per_fragment_drain_vulkan_device() {
    use poot_vulkan_runtime::VulkanContext;

    let Some(ctx) = poot_runtime_common::device_skip::open_or_skip(
        poot_runtime_common::DeviceBackend::Wgpu,
        VulkanContext::new(),
    ) else {
        return;
    };
    let caps = vulkan_rdna3_igpu();
    let dir = work_dir("opaque_drain_alias_vulkan");

    let upload = |role: BufferRole, storage: BufferStorage, bytes: &[u8]| {
        let elems = bytes.len() / storage.element().byte_width();
        let buf = ctx.alloc_storage(role, storage, elems).unwrap();
        buf.write_with(0, bytes.len(), &mut |range, dst| {
            dst.copy_from_slice(&bytes[range]);
        })
        .unwrap();
        buf
    };

    // 1. DenseTiled across 2x4x1x2r4d64, 4x2x2x2r4d32, 4x2x2x4r4d32, and 2x2x4x2r4d32.
    let dense_cases = [
        (
            "vk_dense_2x4_1x2_d64",
            2u32,
            4u32,
            1u32,
            2u32,
            64u32,
            37usize,
            135usize,
            256usize,
            23_040u64,
            DenseTiledWeight::Nk(BufferStorage::f32()),
        ),
        (
            "vk_dense_4x2_2x2_d32_bf16",
            4,
            2,
            2,
            2,
            32,
            131,
            70,
            256,
            15_360,
            DenseTiledWeight::Nk(BufferStorage::bf16_packed()),
        ),
        (
            "vk_dense_4x2_2x4_d32_nk",
            4,
            2,
            2,
            4,
            32,
            133,
            135,
            256,
            20_480,
            DenseTiledWeight::Nk(BufferStorage::f32()),
        ),
        (
            "vk_dense_2x2_4x2_d32_kn",
            2,
            2,
            4,
            2,
            32,
            131,
            70,
            128,
            15_360,
            DenseTiledWeight::KnF32,
        ),
    ];
    for (label, wm, wn, fr, fc, depth, m, n, k, want_lds, weight) in dense_cases {
        let sched = fragment_schedule(wm, wn, fr, fc, depth, k, FragmentLayout::Opaque);
        let tiling = RegisterTiling::of(sched).unwrap();
        let (em, en) = tiling.output_tile();
        let tiles = m.div_ceil(em) * n.div_ceil(en);
        let meta = vec![k as u32, n as u32, m as u32, tiles as u32, 0];
        let grid = [(tiles * tiling.workgroup_lanes()) as u32, 1, 1];
        let req = KernelRequest::Contraction(ContractionSpec::DenseTiled(DenseTiledContraction {
            weight,
            schedule: sched,
            epilogue: None,
            grid,
            meta: meta.clone(),
            precision: OperandPrecision::Narrow(FragmentDtype::F16),
            activation_stored: None,
        }));
        let generated = generate(&req, &caps, &LIMITS).unwrap();
        generated.body.verify().unwrap();
        assert_eq!(
            BodyUse::measure(&generated.body).unwrap().lds_bytes,
            want_lds
        );

        let out_path = artifact_path(&dir, label, CodegenTarget::SpirvVulkan);
        let artifact = compile_kernel(&generated.body, Backend::SpirvVulkan, &out_path).unwrap();
        let kernel = kernel_handle(&generated.body, &artifact).unwrap();

        let act = fill_f32(m * k, 11 + fr as u64, 0.5);
        let w_raw = fill_f32(n * k, 23 + fc as u64, 0.4);
        let (w_buf, w_ref) = match weight {
            DenseTiledWeight::Nk(st) if st == BufferStorage::bf16_packed() => {
                let words = pack_bf16_words(&w_raw);
                let dec: Vec<f32> = w_raw
                    .iter()
                    .map(|&v| poot_tensor::float::bf16_to_f32(poot_tensor::float::f32_to_bf16(v)))
                    .collect();
                (
                    upload(
                        BufferRole::Input,
                        BufferStorage::bf16_packed(),
                        &encode_u32_bytes(&words),
                    ),
                    dec,
                )
            }
            DenseTiledWeight::KnF32 => {
                let mut kn = vec![0.0f32; k * n];
                for c in 0..n {
                    for kk in 0..k {
                        kn[kk * n + c] = w_raw[c * k + kk];
                    }
                }
                (
                    upload(
                        BufferRole::Input,
                        BufferStorage::f32(),
                        &encode_f32_bytes(&kn),
                    ),
                    w_raw,
                )
            }
            DenseTiledWeight::Nk(_) => (
                upload(
                    BufferRole::Input,
                    BufferStorage::f32(),
                    &encode_f32_bytes(&w_raw),
                ),
                w_raw,
            ),
        };
        let a_buf = upload(
            BufferRole::Input,
            BufferStorage::f32(),
            &encode_f32_bytes(&act),
        );
        let m_buf = upload(
            BufferRole::Input,
            BufferStorage::i32(),
            &encode_u32_bytes(&meta),
        );
        let out_buf = upload(
            BufferRole::Output,
            BufferStorage::f32(),
            &encode_f32_bytes(&vec![-999.0; m * n]),
        );
        ctx.dispatch(
            &kernel,
            generated.body.workgroup_size,
            grid,
            &[&a_buf, &w_buf, &m_buf, &out_buf],
        )
        .unwrap_or_else(|e| panic!("{label}: vulkan dispatch failed: {e}"));
        let mut bytes = vec![0u8; m * n * 4];
        out_buf.read_bytes(&mut bytes).unwrap();
        let got = decode_f32_bytes(&bytes);
        let want = host_matmul_nk_f16(m, n, k, &act, &w_ref);
        assert_tier2_close(label, &got, &want, 2e-3, 2e-3);
    }

    // 2. PackedContraction Blocks: Q8_0 (4x2x2x4r4d32 -> 20,480 B) and Q6_K (2x4x1x2r4d64 -> 23,040 B).
    for (label, fmt, wm, wn, fr, fc, depth, m, n, k, want_lds) in [
        (
            "vk_packed_q80_4x2_2x4_d32",
            WeightFormat::Q8_0,
            4u32,
            2u32,
            2u32,
            4u32,
            32u32,
            133usize,
            135usize,
            256usize,
            20_480u64,
        ),
        (
            "vk_packed_q6k_2x4_1x2_d64",
            WeightFormat::Q6_K,
            2,
            4,
            1,
            2,
            64,
            37,
            135,
            256,
            23_040,
        ),
    ] {
        let sched = fragment_schedule(wm, wn, fr, fc, depth, k, FragmentLayout::Opaque);
        let tiling = RegisterTiling::of(sched).unwrap();
        let (em, en) = tiling.output_tile();
        let tiles = m.div_ceil(em) * n.div_ceil(en);
        let meta = vec![k as u32, n as u32, m as u32, tiles as u32, 0];
        let grid = [(tiles * tiling.workgroup_lanes()) as u32, 1, 1];
        let req = KernelRequest::Contraction(ContractionSpec::Packed(PackedContraction {
            format: fmt,
            rows: PackedRows::Blocks,
            schedule: sched,
            epilogue: None,
            grid,
            meta: meta.clone(),
            precision: OperandPrecision::Narrow(FragmentDtype::F16),
            activation_stored: None,
            broadcast_activation: false,
            prologue: None,
        }));
        let generated = generate(&req, &caps, &LIMITS).unwrap();
        generated.body.verify().unwrap();
        assert_eq!(
            BodyUse::measure(&generated.body).unwrap().lds_bytes,
            want_lds
        );

        let out_path = artifact_path(&dir, label, CodegenTarget::SpirvVulkan);
        let artifact = compile_kernel(&generated.body, Backend::SpirvVulkan, &out_path).unwrap();
        let kernel = kernel_handle(&generated.body, &artifact).unwrap();

        let act = fill_f32(m * k, 61, 0.5);
        let payload = poot_quant::test_support::packed::prescribed_scale_payload(fmt, [n, k], 97);
        let mut deq = vec![0.0f32; n * k];
        for row in 0..n {
            payload
                .decode_row(row, &mut deq[row * k..(row + 1) * k])
                .unwrap();
        }
        let a_buf = upload(
            BufferRole::Input,
            BufferStorage::f32(),
            &encode_f32_bytes(&act),
        );
        let src_bufs: Vec<_> = payload
            .weight()
            .sources()
            .iter()
            .map(|&role| {
                let words = poot_quant::packed_source_words(payload.bytes(role));
                upload(
                    BufferRole::Input,
                    BufferStorage::i32(),
                    &encode_u32_bytes(&words),
                )
            })
            .collect();
        let m_buf = upload(
            BufferRole::Input,
            BufferStorage::i32(),
            &encode_u32_bytes(&meta),
        );
        let out_buf = upload(
            BufferRole::Output,
            BufferStorage::f32(),
            &encode_f32_bytes(&vec![-999.0; m * n]),
        );
        let mut bindings: Vec<&_> = vec![&a_buf];
        for b in &src_bufs {
            bindings.push(b);
        }
        bindings.push(&m_buf);
        bindings.push(&out_buf);
        ctx.dispatch(&kernel, generated.body.workgroup_size, grid, &bindings)
            .unwrap_or_else(|e| panic!("{label}: vulkan dispatch failed: {e}"));
        let mut bytes = vec![0u8; m * n * 4];
        out_buf.read_bytes(&mut bytes).unwrap();
        let got = decode_f32_bytes(&bytes);
        let want = host_matmul_nk_f16(m, n, k, &act, &deq);
        assert_tier2_close(label, &got, &want, 3e-3, 2e-3);
    }

    // 3. PackedContraction Indexed: Q6_K (2x4x1x2r4d64 -> 23,040 B) and Q8_0 (4x2x2x2r4d32 -> 15,360 B).
    for (label, fmt, wm, wn, fr, fc, depth, m, n, k, want_lds) in [
        (
            "vk_indexed_q6k_2x4_1x2_d64",
            WeightFormat::Q6_K,
            2u32,
            4u32,
            1u32,
            2u32,
            64u32,
            40usize,
            135usize,
            256usize,
            23_040u64,
        ),
        (
            "vk_indexed_q80_4x2_2x2_d32",
            WeightFormat::Q8_0,
            4,
            2,
            2,
            2,
            32,
            134,
            70,
            256,
            15_360,
        ),
    ] {
        let experts = 4usize;
        let sched = fragment_schedule(wm, wn, fr, fc, depth, k, FragmentLayout::Opaque);
        let tiling = RegisterTiling::of(sched).unwrap();
        let (em, en) = tiling.output_tile();
        let mut ids: Vec<i32> = (0..(m - 2)).map(|r| (r % experts) as i32).collect();
        ids.extend([-1, experts as i32]);
        let groups = build_grouping(&ids, experts, em);
        let grp = ExpertGrouping {
            rows: m,
            experts,
            block: em,
        };
        let tiles = grp.positions().div_ceil(em) * n.div_ceil(en);
        let grid = [(tiles * tiling.workgroup_lanes()) as u32, 1, 1];

        let payloads: Vec<PackedPayload> = (0..experts)
            .map(|e| {
                poot_quant::test_support::packed::prescribed_scale_payload(
                    fmt,
                    [n, k],
                    150 + e as u64 * 23,
                )
            })
            .collect();
        let desc = payloads[0].weight();
        let mut slab_words_meta = Vec::new();
        let mut src_bufs = Vec::new();
        for role in desc.sources() {
            let sw = desc.slab_words(role);
            slab_words_meta.push(sw as u32);
            let mut stacked = vec![0u32; experts * sw + 1];
            for (e, pl) in payloads.iter().enumerate() {
                let words = poot_quant::packed_source_words(pl.bytes(role));
                let payload_words = &words[..words.len() - 1];
                stacked[e * sw..e * sw + payload_words.len()].copy_from_slice(payload_words);
            }
            src_bufs.push(upload(
                BufferRole::Input,
                BufferStorage::i32(),
                &encode_u32_bytes(&stacked),
            ));
        }
        let mut meta = vec![
            k as u32,
            n as u32,
            grp.positions() as u32,
            tiles as u32,
            0,
            experts as u32,
        ];
        meta.extend_from_slice(&slab_words_meta);

        let req = KernelRequest::Contraction(ContractionSpec::Packed(PackedContraction {
            format: fmt,
            rows: PackedRows::Indexed,
            schedule: sched,
            epilogue: None,
            grid,
            meta: meta.clone(),
            precision: OperandPrecision::Narrow(FragmentDtype::F16),
            activation_stored: None,
            broadcast_activation: false,
            prologue: None,
        }));
        let generated = generate(&req, &caps, &LIMITS).unwrap();
        generated.body.verify().unwrap();
        assert_eq!(
            BodyUse::measure(&generated.body).unwrap().lds_bytes,
            want_lds
        );

        let out_path = artifact_path(&dir, label, CodegenTarget::SpirvVulkan);
        let artifact = compile_kernel(&generated.body, Backend::SpirvVulkan, &out_path).unwrap();
        let kernel = kernel_handle(&generated.body, &artifact).unwrap();

        let act = fill_f32(m * k, 71, 0.4);
        let mut deq_experts = Vec::with_capacity(experts);
        for pl in &payloads {
            let mut deq = vec![0.0f32; n * k];
            for row in 0..n {
                pl.decode_row(row, &mut deq[row * k..(row + 1) * k])
                    .unwrap();
            }
            deq_experts.push(deq);
        }
        let mut want = vec![0.0f32; m * n];
        for r in 0..m {
            let id = ids[r];
            if !(0..experts as i32).contains(&id) {
                want[r * n..(r + 1) * n].fill(f32::NAN);
            } else {
                let row_want = host_matmul_nk_f16(
                    1,
                    n,
                    k,
                    &act[r * k..(r + 1) * k],
                    &deq_experts[id as usize],
                );
                want[r * n..(r + 1) * n].copy_from_slice(&row_want);
            }
        }

        let a_buf = upload(
            BufferRole::Input,
            BufferStorage::f32(),
            &encode_f32_bytes(&act),
        );
        let g_buf = upload(
            BufferRole::Input,
            BufferStorage::i32(),
            &encode_i32_bytes(&groups),
        );
        let m_buf = upload(
            BufferRole::Input,
            BufferStorage::i32(),
            &encode_u32_bytes(&meta),
        );
        let out_buf = upload(
            BufferRole::Output,
            BufferStorage::f32(),
            &encode_f32_bytes(&vec![-999.0; m * n]),
        );
        let mut bindings: Vec<&_> = vec![&a_buf, &g_buf];
        for b in &src_bufs {
            bindings.push(b);
        }
        bindings.push(&m_buf);
        bindings.push(&out_buf);
        ctx.dispatch(&kernel, generated.body.workgroup_size, grid, &bindings)
            .unwrap_or_else(|e| panic!("{label}: vulkan dispatch failed: {e}"));
        let mut bytes = vec![0u8; m * n * 4];
        out_buf.read_bytes(&mut bytes).unwrap();
        let got = decode_f32_bytes(&bytes);
        assert_tier2_close(label, &got, &want, 3e-3, 2e-3);
    }

    // 4. SiblingTiled: Dense F32 (4x2x2x2r4d32 -> 15,360 B) and Packed Q8_0 (4x2x2x4r4d32 -> 20,480 B).
    for (label, weights, wm, wn, fr, fc, depth, want_lds, ns) in [
        (
            "vk_sibling_dense_4x2_2x2_d32",
            SiblingTiledWeights::Dense(BufferStorage::f32()),
            4u32,
            2u32,
            2u32,
            2u32,
            32u32,
            15_360u64,
            vec![70usize, 20usize],
        ),
        (
            "vk_sibling_q80_4x2_2x4_d32",
            SiblingTiledWeights::Packed(WeightFormat::Q8_0),
            4,
            2,
            2,
            4,
            32,
            20_480,
            vec![132usize, 36usize],
        ),
    ] {
        let (m, k) = (131usize, 256usize);
        let sched = fragment_schedule(wm, wn, fr, fc, depth, k, FragmentLayout::Opaque);
        let tiling = RegisterTiling::of(sched).unwrap();
        let (em, en) = tiling.output_tile();
        let tiles = m.div_ceil(em) * ns.iter().map(|&n_s| n_s.div_ceil(en)).sum::<usize>();
        let meta = vec![k as u32, m as u32, tiles as u32, 0, tiles as u32];
        let grid = [(tiles * tiling.workgroup_lanes()) as u32, 1, 1];
        let spec = SiblingTiledSpec {
            weights,
            schedule: sched,
            k,
            m_rows: m,
            ns: ns.clone(),
            epilogues: vec![None; ns.len()],
            combined: None,
            precision: OperandPrecision::Narrow(FragmentDtype::F16),
            activation_stored: None,
            grid,
            meta: meta.clone(),
        };
        let generated = generate(
            &KernelRequest::Contraction(ContractionSpec::SiblingTiled(spec)),
            &caps,
            &LIMITS,
        )
        .unwrap();
        generated.body.verify().unwrap();
        assert_eq!(
            BodyUse::measure(&generated.body).unwrap().lds_bytes,
            want_lds
        );

        let out_path = artifact_path(&dir, label, CodegenTarget::SpirvVulkan);
        let artifact = compile_kernel(&generated.body, Backend::SpirvVulkan, &out_path).unwrap();
        let kernel = kernel_handle(&generated.body, &artifact).unwrap();

        let act = fill_f32(m * k, 89, 0.5);
        let a_buf = upload(
            BufferRole::Input,
            BufferStorage::f32(),
            &encode_f32_bytes(&act),
        );
        let mut read_bufs = Vec::new();
        let mut expected = Vec::new();
        for (s, &n_s) in ns.iter().enumerate() {
            match weights {
                SiblingTiledWeights::Dense(_) => {
                    let w = fill_f32(n_s * k, 400 + s as u64 * 17, 0.4);
                    read_bufs.push(upload(
                        BufferRole::Input,
                        BufferStorage::f32(),
                        &encode_f32_bytes(&w),
                    ));
                    expected.push(host_matmul_nk_f16(m, n_s, k, &act, &w));
                }
                SiblingTiledWeights::Packed(fmt) => {
                    let pl = poot_quant::test_support::packed::prescribed_scale_payload(
                        fmt,
                        [n_s, k],
                        500 + s as u64 * 17,
                    );
                    for role in pl.weight().sources() {
                        let words = poot_quant::packed_source_words(pl.bytes(role));
                        read_bufs.push(upload(
                            BufferRole::Input,
                            BufferStorage::i32(),
                            &encode_u32_bytes(&words),
                        ));
                    }
                    let mut deq = vec![0.0f32; n_s * k];
                    for row in 0..n_s {
                        pl.decode_row(row, &mut deq[row * k..(row + 1) * k])
                            .unwrap();
                    }
                    expected.push(host_matmul_nk_f16(m, n_s, k, &act, &deq));
                }
                SiblingTiledWeights::PackedIndexed { .. } => unreachable!(),
            }
        }
        let m_buf = upload(
            BufferRole::Input,
            BufferStorage::i32(),
            &encode_u32_bytes(&meta),
        );
        let out_bufs: Vec<_> = ns
            .iter()
            .map(|&n_s| {
                upload(
                    BufferRole::Output,
                    BufferStorage::f32(),
                    &encode_f32_bytes(&vec![-999.0; m * n_s]),
                )
            })
            .collect();
        let mut bindings: Vec<&_> = vec![&a_buf];
        for b in &read_bufs {
            bindings.push(b);
        }
        bindings.push(&m_buf);
        for b in &out_bufs[1..] {
            bindings.push(b);
        }
        bindings.push(&out_bufs[0]);
        ctx.dispatch(&kernel, generated.body.workgroup_size, grid, &bindings)
            .unwrap_or_else(|e| panic!("{label}: vulkan dispatch failed: {e}"));
        for (s, (buf, want)) in out_bufs.iter().zip(expected.iter()).enumerate() {
            let mut bytes = vec![0u8; want.len() * 4];
            buf.read_bytes(&mut bytes).unwrap();
            let got = decode_f32_bytes(&bytes);
            assert_tier2_close(&format!("{label}[{s}]"), &got, want, 3e-3, 2e-3);
        }
    }
}
