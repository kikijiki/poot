//! SC-002 (POOT-1776 / POOT-1779): multi-backend parity for `ContractionSpec::SiblingTiled`
//! across `poot-kernel-ir::interp`, codegen (`SpirvVulkan`, `AmdGcn`, `Nvptx`), `wgpu`, raw Vulkan
//! (`POOT_VULKAN_VALIDATION=1`), and ROCm (`gfx1151`).
//!
//! Covers:
//! - Ragged `N_i` including non-tile-multiples `N = 4` and `N = 32` (and ragged `M`).
//! - `Dense` (`F32`, `BF16`, `F16`) and `Packed` (`Q8_0`, `Q4_K`) weights.
//! - `Exact` (`RegisterTiled`) and `Narrow(F16)` / `Narrow(Bf16)` (`FragmentTiled` and `RegisterTiled`).
//! - `activation_stored = None`, `Some(F16)`, and `Some(Bf16)`.
//! - Per-sibling `Option<Epilogue>` including widened `BF16` bias, `SiLU`, and independent narrow `F16`
//!   output stores alongside `F32` outputs.
//! - 2-D folded grids and watchdog chunked `[tile_offset, tile_end)` dispatches.
//! - Red mutation: dropping per-sibling `N_s` column clamping causes OOB traps in `interp` and sentinel
//!   corruption / parity failures on GPU backends.

use std::path::PathBuf;

use poot_codegen::{
    CodegenTarget, artifact_path, compile as codegen_compile, compile_kernel, kernel_handle,
};
use poot_eval::round_to_fragment;
use poot_graph_ir::{ExpertGrouping, FragmentDtype, OperandPrecision};
use poot_kernel_ir::interp::{Buffer as InterpBuffer, run as interp_run};
use poot_kernel_ir::{BinOp, Body, MathOp, Ty, UnOp};
use poot_kernelgen::{
    BodyLimits, ContractionSpec, DenseTiledWeight, Epilogue, EpilogueInput, EpilogueLeaf,
    EpilogueStep, Feasibility, FloatOp, FusedScalarOp, KernelRequest, RegisterTiling, Schedule,
    SiblingTiledSpec, SiblingTiledWeights, StagedWeight, TiledRows, TiledShape, WeightLayout,
    generate,
};
use poot_quant::{PackedPayload, WeightFormat};
use poot_runtime_common::BufferRole;
use poot_target::{AmdArch, Backend, BufferStorage, DeviceCaps, ElementKind, Queried};
use poot_test_util::device_caps::{default_caps_for, vulkan_rdna3_igpu, wgpu_rdna3_igpu};

const LIMITS: BodyLimits = BodyLimits {
    max_instructions: std::num::NonZeroUsize::new(1 << 22).unwrap(),
    max_locals: std::num::NonZeroUsize::new(1 << 18).unwrap(),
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

fn pack_u16_pairs(words: &[u16]) -> Vec<u32> {
    assert_eq!(words.len() % 2, 0);
    words
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&[lo, hi]| u32::from(lo) | (u32::from(hi) << 16))
        .collect()
}

fn encode_f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn encode_u32_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn encode_u16_bytes(words: &[u16]) -> Vec<u8> {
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

fn decode_f16_bytes(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| poot_tensor::float::f16_to_f32(u16::from_le_bytes(c)))
        .collect()
}

fn decode_bf16_bytes(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| poot_tensor::float::bf16_to_f32(u16::from_le_bytes(c)))
        .collect()
}

fn bytes_to_u32_words(bytes: &[u8]) -> Vec<u32> {
    assert_eq!(bytes.len() % 4, 0);
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect()
}

/// Build an epilogue: `silu(head + bias)` with optional widened `BF16` bias and optional narrow output store.
fn bias_silu_epilogue(
    m: usize,
    n: usize,
    bias_storage: Option<BufferStorage>,
    store: Option<FragmentDtype>,
) -> Epilogue {
    let mut steps = Vec::new();
    let bias_input = if bias_storage.is_some() {
        steps.push(EpilogueStep {
            op: FloatOp::new(FusedScalarOp::Widen).unwrap(),
            inputs: vec![EpilogueInput::Leaf(0)],
        });
        EpilogueInput::Step(0)
    } else {
        EpilogueInput::Leaf(0)
    };
    let add_idx = steps.len();
    steps.push(EpilogueStep {
        op: FloatOp::new(FusedScalarOp::Binary(BinOp::Add)).unwrap(),
        inputs: vec![EpilogueInput::Head, bias_input],
    });
    let neg_idx = steps.len();
    steps.push(EpilogueStep {
        op: FloatOp::new(FusedScalarOp::Unary(UnOp::Neg)).unwrap(),
        inputs: vec![EpilogueInput::Step(add_idx)],
    });
    let exp_idx = steps.len();
    steps.push(EpilogueStep {
        op: FloatOp::new(FusedScalarOp::Math(MathOp::Exp)).unwrap(),
        inputs: vec![EpilogueInput::Step(neg_idx)],
    });
    let denom_idx = steps.len();
    steps.push(EpilogueStep {
        op: FloatOp::new(FusedScalarOp::Binary(BinOp::Add)).unwrap(),
        inputs: vec![EpilogueInput::Step(exp_idx), EpilogueInput::Lit(1.0)],
    });
    let silu_idx = steps.len();
    steps.push(EpilogueStep {
        op: FloatOp::new(FusedScalarOp::Binary(BinOp::Div)).unwrap(),
        inputs: vec![EpilogueInput::Step(add_idx), EpilogueInput::Step(denom_idx)],
    });
    let output = if let Some(dt) = store {
        let narrow_idx = steps.len();
        steps.push(EpilogueStep {
            op: FloatOp::new(FusedScalarOp::Narrow(dt)).unwrap(),
            inputs: vec![EpilogueInput::Step(silu_idx)],
        });
        EpilogueInput::Step(narrow_idx)
    } else {
        EpilogueInput::Step(silu_idx)
    };
    Epilogue {
        dt: Ty::F32,
        out_shape: vec![m, n],
        leaves: vec![EpilogueLeaf {
            shape: vec![n],
            storage: bias_storage,
        }],
        steps,
        output,
    }
}

/// Build an epilogue: `(head + bias) * 0.5`.
fn bias_scale_epilogue(m: usize, n: usize, bias_storage: Option<BufferStorage>) -> Epilogue {
    let mut steps = Vec::new();
    let bias_input = if bias_storage.is_some() {
        steps.push(EpilogueStep {
            op: FloatOp::new(FusedScalarOp::Widen).unwrap(),
            inputs: vec![EpilogueInput::Leaf(0)],
        });
        EpilogueInput::Step(0)
    } else {
        EpilogueInput::Leaf(0)
    };
    let add_idx = steps.len();
    steps.push(EpilogueStep {
        op: FloatOp::new(FusedScalarOp::Binary(BinOp::Add)).unwrap(),
        inputs: vec![EpilogueInput::Head, bias_input],
    });
    let mul_idx = steps.len();
    steps.push(EpilogueStep {
        op: FloatOp::new(FusedScalarOp::Binary(BinOp::Mul)).unwrap(),
        inputs: vec![EpilogueInput::Step(add_idx), EpilogueInput::Lit(0.5)],
    });
    Epilogue {
        dt: Ty::F32,
        out_shape: vec![m, n],
        leaves: vec![EpilogueLeaf {
            shape: vec![n],
            storage: bias_storage,
        }],
        steps,
        output: EpilogueInput::Step(mul_idx),
    }
}

fn silu_f32(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn round_prec(precision: OperandPrecision, stored: Option<FragmentDtype>, x: f32) -> f32 {
    match precision.fragment_dtype() {
        Some(dt) if stored != Some(dt) => round_to_fragment(dt, x),
        _ => x,
    }
}

/// Host reference for one sibling `[m, k] x [n, k]^T` under `precision`, plus optional epilogue.
#[expect(
    clippy::too_many_arguments,
    reason = "test reference helper takes explicit shape and precision dimensions"
)]
fn host_sibling_ref(
    m: usize,
    k: usize,
    n: usize,
    precision: OperandPrecision,
    act_stored: Option<FragmentDtype>,
    w_stored: Option<FragmentDtype>,
    act: &[f32],
    w_f32: &[f32],
    epilogue_kind: Option<(&[f32], bool, Option<FragmentDtype>)>,
) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut acc = 0.0f64;
            for kk in 0..k {
                let a = round_prec(precision, act_stored, act[r * k + kk]) as f64;
                let w = round_prec(precision, w_stored, w_f32[c * k + kk]) as f64;
                acc += a * w;
            }
            let mut v = acc as f32;
            if let Some((bias, is_silu, store)) = epilogue_kind {
                v += bias[c];
                if is_silu {
                    v = silu_f32(v);
                } else {
                    v *= 0.5;
                }
                if let Some(dt) = store {
                    v = round_to_fragment(dt, v);
                }
            }
            out[r * n + c] = v;
        }
    }
    out
}

fn assert_tier2_close(label: &str, got: &[f32], want: &[f32], abs_tol: f32, rel_tol: f32) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        if w.is_nan() {
            assert!(
                g.is_nan(),
                "{label}[{i}]: expected NaN on invalid expert row, got {g}"
            );
            continue;
        }
        assert!(g.is_finite(), "{label}[{i}]: non-finite got={g}");
        let diff = (g - w).abs();
        let bound = abs_tol + rel_tol * w.abs();
        assert!(
            diff <= bound,
            "{label}[{i}]: got={g} want={w} diff={diff} > bound={bound}"
        );
    }
}

fn build_expert_grouping_words(ids: &[i32], experts: usize, block: usize) -> Vec<u32> {
    let rows = ids.len();
    let layout = ExpertGrouping {
        rows,
        experts,
        block,
    };
    let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); experts + 1];
    for (r, &id) in ids.iter().enumerate() {
        let b = if id >= 0 && (id as usize) < experts {
            id as usize
        } else {
            experts
        };
        buckets[b].push(r as u32);
    }
    let sentinel = rows as u32;
    let mut positions = Vec::with_capacity(layout.positions());
    let mut tile_buckets = Vec::with_capacity(layout.tiles());
    for (b, bucket_rows) in buckets.into_iter().enumerate() {
        if bucket_rows.is_empty() {
            continue;
        }
        let tiles_needed = bucket_rows.len().div_ceil(block);
        positions.extend_from_slice(&bucket_rows);
        positions.resize(
            positions.len() + tiles_needed * block - bucket_rows.len(),
            sentinel,
        );
        tile_buckets.resize(tile_buckets.len() + tiles_needed, b as u32);
    }
    assert!(positions.len() <= layout.positions());
    positions.resize(layout.positions(), sentinel);
    tile_buckets.resize(layout.tiles(), experts as u32);
    positions.extend(tile_buckets);
    positions
}

fn combined_swiglu_epilogue(m: usize, n: usize, store: Option<FragmentDtype>) -> Epilogue {
    let mut steps = vec![
        EpilogueStep {
            op: FloatOp::new(FusedScalarOp::Unary(UnOp::Neg)).unwrap(),
            inputs: vec![EpilogueInput::Head],
        },
        EpilogueStep {
            op: FloatOp::new(FusedScalarOp::Math(MathOp::Exp)).unwrap(),
            inputs: vec![EpilogueInput::Step(0)],
        },
        EpilogueStep {
            op: FloatOp::new(FusedScalarOp::Binary(BinOp::Add)).unwrap(),
            inputs: vec![EpilogueInput::Step(1), EpilogueInput::Lit(1.0)],
        },
        EpilogueStep {
            op: FloatOp::new(FusedScalarOp::Binary(BinOp::Div)).unwrap(),
            inputs: vec![EpilogueInput::Head, EpilogueInput::Step(2)],
        },
        EpilogueStep {
            op: FloatOp::new(FusedScalarOp::Binary(BinOp::Mul)).unwrap(),
            inputs: vec![EpilogueInput::Step(3), EpilogueInput::Sibling(1)],
        },
    ];
    let output = if let Some(dt) = store {
        steps.push(EpilogueStep {
            op: FloatOp::new(FusedScalarOp::Narrow(dt)).unwrap(),
            inputs: vec![EpilogueInput::Step(4)],
        });
        EpilogueInput::Step(5)
    } else {
        EpilogueInput::Step(4)
    };
    Epilogue {
        dt: Ty::F32,
        out_shape: vec![m, n],
        leaves: Vec::new(),
        steps,
        output,
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "grouped indexed test fixture helper takes explicit dimensions and precision knobs"
)]
fn build_packed_indexed_fixture(
    caps: &DeviceCaps,
    tokens: usize,
    divisor: usize,
    experts: usize,
    k: usize,
    ns: &[usize],
    format: WeightFormat,
    precision: OperandPrecision,
    act_stored: Option<FragmentDtype>,
    combined_store: Option<Option<FragmentDtype>>,
    force_scalar: bool,
) -> Fixture {
    let m = tokens * divisor;
    let is_combined = combined_store.is_some();
    let narrowed = if force_scalar {
        None
    } else {
        precision.fragment_dtype()
    };
    let tiling = if is_combined {
        assert_eq!(ns.len(), 2);
        assert_eq!(ns[0], ns[1]);
        [32usize, 16, 64, 8]
            .into_iter()
            .find_map(|block| {
                let probe_shape = TiledShape {
                    blocks: 1,
                    m_per_block: m,
                    out_per_block: ns[0],
                    k,
                    layout: WeightLayout::Nk,
                    rows: TiledRows::Grouped {
                        groups: experts + 1,
                        block,
                    },
                    narrowed,
                    weight: StagedWeight::Packed(format),
                    activation_stored: act_stored,
                };
                RegisterTiling::combined_sibling_tiling(probe_shape, 2, caps, Feasibility::Model)
            })
            .expect("combined_sibling_tiling must exist")
    } else {
        [32usize, 16, 64, 8]
            .into_iter()
            .find_map(|block| {
                let rep_shape = TiledShape {
                    blocks: 1,
                    m_per_block: m,
                    out_per_block: ns.iter().sum(),
                    k,
                    layout: WeightLayout::Nk,
                    rows: TiledRows::Grouped {
                        groups: experts + 1,
                        block,
                    },
                    narrowed,
                    weight: StagedWeight::Packed(format),
                    activation_stored: act_stored,
                };
                RegisterTiling::sibling_tiling(rep_shape, ns, caps, Feasibility::Model)
            })
            .expect("sibling_tiling must exist")
    };
    let schedule = tiling.schedule();
    let (edge_m, edge_n) = schedule.output_tile().unwrap();

    // Leave expert 1 completely unpicked so sentinel empty tiles exist, and place invalid expert IDs
    // (-1 and experts as i32) on two routed rows to verify NaN row poisoning while valid rows match.
    let ids: Vec<i32> = (0..m)
        .map(|r| {
            if r == 3 {
                -1
            } else if r + 1 == m {
                experts as i32
            } else {
                match r % 3 {
                    0 => 0,
                    1 => (2 % experts) as i32,
                    _ => (3 % experts) as i32,
                }
            }
        })
        .collect();
    let group_words = build_expert_grouping_words(&ids, experts, edge_m);
    let grouping = ExpertGrouping {
        rows: m,
        experts,
        block: edge_m,
    };
    let grid_m_tiles = grouping.tiles();
    let n_tiles = if is_combined {
        ns[0].div_ceil(edge_n)
    } else {
        ns.iter().map(|&n| n.div_ceil(edge_n)).sum::<usize>()
    };
    let total_tiles = grid_m_tiles * n_tiles;

    let raw_act = fill_f32(tokens * k, 31, 0.35);
    let (act_storage, act_bytes, act_ref) = match act_stored {
        None => (BufferStorage::f32(), encode_f32_bytes(&raw_act), raw_act),
        Some(FragmentDtype::F16) => {
            let words: Vec<u16> = raw_act
                .iter()
                .map(|&v| poot_tensor::float::f32_to_f16(v))
                .collect();
            let decoded: Vec<f32> = words
                .iter()
                .map(|&w| poot_tensor::float::f16_to_f32(w))
                .collect();
            (BufferStorage::f16(), encode_u16_bytes(&words), decoded)
        }
        Some(FragmentDtype::Bf16) => {
            let words: Vec<u16> = raw_act
                .iter()
                .map(|&v| poot_tensor::float::f32_to_bf16(v))
                .collect();
            let decoded: Vec<f32> = words
                .iter()
                .map(|&w| poot_tensor::float::bf16_to_f32(w))
                .collect();
            (BufferStorage::bf16(), encode_u16_bytes(&words), decoded)
        }
    };

    let mut extra_reads: Vec<(BufferStorage, Vec<u8>)> = Vec::new();
    let mut slab_words: Vec<u32> = Vec::new();
    // weights_deq[s][e] = [n_s * k] f32
    let mut weights_deq: Vec<Vec<Vec<f32>>> = Vec::with_capacity(ns.len());
    let d_q6_bits = poot_tensor::float::f32_to_f16(1.0 / 512.0).to_le_bytes();
    for (s, &n_s) in ns.iter().enumerate() {
        let mut per_exp_payloads = Vec::with_capacity(experts);
        let mut per_exp_deq = Vec::with_capacity(experts);
        for e in 0..experts {
            let base = poot_quant::test_support::packed::prescribed_scale_payload(
                format,
                [n_s, k],
                700 + s as u64 * 101 + e as u64 * 13,
            );
            let payload = if format == WeightFormat::Q6_K {
                let desc = base.weight();
                let srcs: Vec<_> = desc
                    .sources()
                    .into_iter()
                    .map(|role| {
                        let mut bytes = base.bytes(role).to_vec();
                        for blk in bytes.as_chunks_mut::<210>().0 {
                            blk[208..210].copy_from_slice(&d_q6_bits);
                        }
                        (role, poot_quant::StoredBytes::from(bytes))
                    })
                    .collect();
                PackedPayload::try_new(desc, srcs).unwrap()
            } else {
                base
            };
            let mut deq = vec![0.0f32; n_s * k];
            for row in 0..n_s {
                payload
                    .decode_row(row, &mut deq[row * k..(row + 1) * k])
                    .unwrap();
            }
            per_exp_payloads.push(payload);
            per_exp_deq.push(deq);
        }
        let desc = per_exp_payloads[0].weight();
        for role in desc.sources() {
            let slab = desc.slab_bytes(role);
            slab_words.push((slab / 4) as u32);
            let mut stacked_bytes = Vec::with_capacity(slab * experts);
            for (e, payload) in per_exp_payloads.iter().enumerate() {
                stacked_bytes.extend_from_slice(payload.bytes(role));
                stacked_bytes.resize((e + 1) * slab, 0);
            }
            let words = poot_quant::packed_source_words(&stacked_bytes);
            extra_reads.push((BufferStorage::i32(), encode_u32_bytes(&words)));
        }
        weights_deq.push(per_exp_deq);
    }
    // `groups` buffer immediately follows the stacked weight carriers.
    extra_reads.push((BufferStorage::i32(), encode_u32_bytes(&group_words)));

    let dot_row = |s: usize, r: usize, c: usize| -> f32 {
        let eid = ids[r];
        if eid < 0 || (eid as usize) >= experts {
            return f32::NAN;
        }
        let act_row = r / divisor;
        let w = &weights_deq[s][eid as usize][c * k..(c + 1) * k];
        let mut acc = 0.0f64;
        for kk in 0..k {
            let a = round_prec(precision, act_stored, act_ref[act_row * k + kk]) as f64;
            let b = round_prec(precision, None, w[kk]) as f64;
            acc += a * b;
        }
        acc as f32
    };

    let (epilogues, combined, outputs) = if let Some(store_dt) = combined_store {
        let n = ns[0];
        let ep = combined_swiglu_epilogue(m, n, store_dt);
        let mut expected = vec![0.0f32; m * n];
        for r in 0..m {
            for c in 0..n {
                let g = dot_row(0, r, c);
                let u = dot_row(1, r, c);
                let mut v = if g.is_nan() || u.is_nan() {
                    f32::NAN
                } else {
                    silu_f32(g) * u
                };
                if let Some(dt) = store_dt
                    && !v.is_nan()
                {
                    v = round_to_fragment(dt, v);
                }
                expected[r * n + c] = v;
            }
        }
        let out_st = match store_dt {
            None => BufferStorage::f32(),
            Some(FragmentDtype::F16) => BufferStorage::f16(),
            Some(FragmentDtype::Bf16) => BufferStorage::bf16(),
        };
        (Vec::new(), Some(ep), vec![(out_st, m * n, expected)])
    } else {
        let bias0 = fill_f32(ns[0], 911, 0.2);
        extra_reads.push((BufferStorage::f32(), encode_f32_bytes(&bias0)));
        let store0 = if act_stored == Some(FragmentDtype::F16) {
            Some(FragmentDtype::F16)
        } else {
            None
        };
        let ep0 = bias_silu_epilogue(m, ns[0], None, store0);
        let mut out_vec = Vec::with_capacity(ns.len());
        for (s, &n_s) in ns.iter().enumerate() {
            let mut expected = vec![0.0f32; m * n_s];
            for r in 0..m {
                for c in 0..n_s {
                    let mut v = dot_row(s, r, c);
                    if s == 0 && !v.is_nan() {
                        v = silu_f32(v + bias0[c]);
                        if let Some(dt) = store0 {
                            v = round_to_fragment(dt, v);
                        }
                    }
                    expected[r * n_s + c] = v;
                }
            }
            let st = if s == 0 {
                match store0 {
                    Some(FragmentDtype::F16) => BufferStorage::f16(),
                    Some(FragmentDtype::Bf16) => BufferStorage::bf16(),
                    None => BufferStorage::f32(),
                }
            } else {
                BufferStorage::f32()
            };
            out_vec.push((st, m * n_s, expected));
        }
        let mut eps = vec![None; ns.len()];
        eps[0] = Some(ep0);
        (eps, None, out_vec)
    };

    let mut meta = vec![
        k as u32,
        m as u32,
        total_tiles as u32,
        0u32,
        total_tiles as u32,
        grouping.positions() as u32,
        experts as u32,
    ];
    meta.extend_from_slice(&slab_words);

    let wg_lanes = tiling.workgroup_lanes();
    let spec = SiblingTiledSpec {
        weights: SiblingTiledWeights::PackedIndexed {
            format,
            experts,
            act_row_divisor: divisor,
        },
        schedule,
        k,
        m_rows: m,
        ns: ns.to_vec(),
        epilogues,
        combined,
        precision,
        activation_stored: act_stored,
        grid: [(total_tiles * wg_lanes) as u32, 1, 1],
        meta,
    };
    let generated = generate(
        &KernelRequest::Contraction(ContractionSpec::SiblingTiled(spec.clone())),
        caps,
        &LIMITS,
    )
    .expect("generate PackedIndexed SiblingTiled");
    generated.body.verify().expect("body.verify()");

    Fixture {
        spec,
        body: generated.body,
        act_storage,
        act_bytes,
        extra_reads,
        outputs,
        total_tiles,
    }
}

/// Prepared test fixture for one `SiblingTiledSpec`: inputs, expected per-sibling f32 outputs, and
/// per-sibling output storage kinds.
struct Fixture {
    spec: SiblingTiledSpec,
    body: Body,
    act_storage: BufferStorage,
    act_bytes: Vec<u8>,
    /// `(storage, bytes)` for every weight carrier and every epilogue extra leaf, in kernel param order.
    extra_reads: Vec<(BufferStorage, Vec<u8>)>,
    /// `(storage, elems, expected_f32)` for siblings `0..S`.
    outputs: Vec<(BufferStorage, usize, Vec<f32>)>,
    total_tiles: usize,
}

#[derive(Clone, Copy)]
enum TestWeightKind {
    DenseF32,
    DenseBf16,
    DenseF16,
    Packed(WeightFormat),
}

#[derive(Clone, Copy)]
enum TestEpilogue {
    None,
    BiasSiluF32 { bf16_bias: bool },
    BiasSiluNarrow(FragmentDtype),
    BiasScaleF32 { bf16_bias: bool },
}

#[expect(
    clippy::too_many_arguments,
    reason = "test reference helper takes explicit shape and precision dimensions"
)]
fn build_fixture(
    caps: &DeviceCaps,
    m: usize,
    k: usize,
    ns: &[usize],
    weight_kind: TestWeightKind,
    precision: OperandPrecision,
    act_stored: Option<FragmentDtype>,
    epilogue_modes: &[TestEpilogue],
    force_scalar: bool,
) -> Fixture {
    assert_eq!(ns.len(), epilogue_modes.len());
    let (weights_spec, staged_weight, w_stored) = match weight_kind {
        TestWeightKind::DenseF32 => (
            SiblingTiledWeights::Dense(BufferStorage::f32()),
            StagedWeight::Dense {
                bits: DenseTiledWeight::Nk(BufferStorage::f32()).bits(),
            },
            None,
        ),
        TestWeightKind::DenseBf16 => (
            SiblingTiledWeights::Dense(BufferStorage::bf16_packed()),
            StagedWeight::Dense {
                bits: DenseTiledWeight::Nk(BufferStorage::bf16_packed()).bits(),
            },
            Some(FragmentDtype::Bf16),
        ),
        TestWeightKind::DenseF16 => (
            SiblingTiledWeights::Dense(BufferStorage::f16_packed()),
            StagedWeight::Dense {
                bits: DenseTiledWeight::Nk(BufferStorage::f16_packed()).bits(),
            },
            Some(FragmentDtype::F16),
        ),
        TestWeightKind::Packed(fmt) => (
            SiblingTiledWeights::Packed(fmt),
            StagedWeight::Packed(fmt),
            None,
        ),
    };

    let rep_shape = TiledShape {
        blocks: 1,
        m_per_block: m,
        out_per_block: ns.iter().sum(),
        k,
        layout: WeightLayout::Nk,
        rows: TiledRows::Dense,
        narrowed: if force_scalar {
            None
        } else {
            precision.fragment_dtype()
        },
        weight: staged_weight,
        activation_stored: act_stored,
    };
    let tiling = RegisterTiling::sibling_tiling(rep_shape, ns, caps, Feasibility::Model)
        .expect("sibling_tiling must exist for test shape");
    let schedule = tiling.schedule();
    if !force_scalar && precision.fragment_dtype().is_some() && caps.matrix_units.known().is_some()
    {
        assert!(
            matches!(schedule, Schedule::FragmentTiled { .. }),
            "expected FragmentTiled schedule, got {schedule:?}"
        );
    }

    let (edge_m, edge_n) = schedule.output_tile().unwrap();
    let total_tiles = m.div_ceil(edge_m) * ns.iter().map(|&n| n.div_ceil(edge_n)).sum::<usize>();

    let raw_act = fill_f32(m * k, 11, 0.7);
    let (act_storage, act_bytes, act_ref) = match act_stored {
        None => (BufferStorage::f32(), encode_f32_bytes(&raw_act), raw_act),
        Some(FragmentDtype::F16) => {
            let words: Vec<u16> = raw_act
                .iter()
                .map(|&v| poot_tensor::float::f32_to_f16(v))
                .collect();
            let decoded: Vec<f32> = words
                .iter()
                .map(|&w| poot_tensor::float::f16_to_f32(w))
                .collect();
            (BufferStorage::f16(), encode_u16_bytes(&words), decoded)
        }
        Some(FragmentDtype::Bf16) => {
            let words: Vec<u16> = raw_act
                .iter()
                .map(|&v| poot_tensor::float::f32_to_bf16(v))
                .collect();
            let decoded: Vec<f32> = words
                .iter()
                .map(|&w| poot_tensor::float::bf16_to_f32(w))
                .collect();
            (BufferStorage::bf16(), encode_u16_bytes(&words), decoded)
        }
    };

    let mut extra_reads: Vec<(BufferStorage, Vec<u8>)> = Vec::new();
    let mut weights_f32: Vec<Vec<f32>> = Vec::with_capacity(ns.len());
    for (s, &n) in ns.iter().enumerate() {
        let seed = 100 + s as u64 * 17;
        match weight_kind {
            TestWeightKind::DenseF32 => {
                let w = fill_f32(n * k, seed, 0.4);
                extra_reads.push((BufferStorage::f32(), encode_f32_bytes(&w)));
                weights_f32.push(w);
            }
            TestWeightKind::DenseBf16 => {
                let w = fill_f32(n * k, seed, 0.4);
                let words: Vec<u16> = w
                    .iter()
                    .map(|&v| poot_tensor::float::f32_to_bf16(v))
                    .collect();
                let decoded: Vec<f32> = words
                    .iter()
                    .map(|&u| poot_tensor::float::bf16_to_f32(u))
                    .collect();
                extra_reads.push((
                    BufferStorage::bf16_packed(),
                    encode_u32_bytes(&pack_u16_pairs(&words)),
                ));
                weights_f32.push(decoded);
            }
            TestWeightKind::DenseF16 => {
                let w = fill_f32(n * k, seed, 0.4);
                let words: Vec<u16> = w
                    .iter()
                    .map(|&v| poot_tensor::float::f32_to_f16(v))
                    .collect();
                let decoded: Vec<f32> = words
                    .iter()
                    .map(|&u| poot_tensor::float::f16_to_f32(u))
                    .collect();
                extra_reads.push((
                    BufferStorage::f16_packed(),
                    encode_u32_bytes(&pack_u16_pairs(&words)),
                ));
                weights_f32.push(decoded);
            }
            TestWeightKind::Packed(fmt) => {
                let payload: PackedPayload =
                    poot_quant::test_support::packed::prescribed_scale_payload(fmt, [n, k], seed);
                let desc = payload.weight();
                for role in desc.sources() {
                    let words = poot_quant::packed_source_words(payload.bytes(role));
                    extra_reads.push((BufferStorage::i32(), encode_u32_bytes(&words)));
                }
                let mut deq = vec![0.0f32; n * k];
                for row in 0..n {
                    payload
                        .decode_row(row, &mut deq[row * k..(row + 1) * k])
                        .unwrap();
                }
                weights_f32.push(deq);
            }
        }
    }

    let mut epilogues: Vec<Option<Epilogue>> = Vec::with_capacity(ns.len());
    let mut outputs: Vec<(BufferStorage, usize, Vec<f32>)> = Vec::with_capacity(ns.len());
    for (s, (&n, &mode)) in ns.iter().zip(epilogue_modes.iter()).enumerate() {
        let seed = 500 + s as u64 * 23;
        match mode {
            TestEpilogue::None => {
                epilogues.push(None);
                let expected = host_sibling_ref(
                    m,
                    k,
                    n,
                    precision,
                    act_stored,
                    w_stored,
                    &act_ref,
                    &weights_f32[s],
                    None,
                );
                outputs.push((BufferStorage::f32(), m * n, expected));
            }
            TestEpilogue::BiasSiluF32 { bf16_bias } => {
                let raw_b = fill_f32(n, seed, 0.25);
                let (b_storage, ep_storage, b_bytes, b_ref) = if bf16_bias {
                    let words: Vec<u16> = raw_b
                        .iter()
                        .map(|&v| poot_tensor::float::f32_to_bf16(v))
                        .collect();
                    let dec: Vec<f32> = words
                        .iter()
                        .map(|&u| poot_tensor::float::bf16_to_f32(u))
                        .collect();
                    (
                        BufferStorage::bf16_packed(),
                        Some(BufferStorage::bf16_packed()),
                        encode_u32_bytes(&pack_u16_pairs(&words)),
                        dec,
                    )
                } else {
                    (BufferStorage::f32(), None, encode_f32_bytes(&raw_b), raw_b)
                };
                extra_reads.push((b_storage, b_bytes));
                epilogues.push(Some(bias_silu_epilogue(m, n, ep_storage, None)));
                let expected = host_sibling_ref(
                    m,
                    k,
                    n,
                    precision,
                    act_stored,
                    w_stored,
                    &act_ref,
                    &weights_f32[s],
                    Some((&b_ref, true, None)),
                );
                outputs.push((BufferStorage::f32(), m * n, expected));
            }
            TestEpilogue::BiasSiluNarrow(store_dt) => {
                let raw_b = fill_f32(n, seed, 0.25);
                extra_reads.push((BufferStorage::f32(), encode_f32_bytes(&raw_b)));
                epilogues.push(Some(bias_silu_epilogue(m, n, None, Some(store_dt))));
                let expected = host_sibling_ref(
                    m,
                    k,
                    n,
                    precision,
                    act_stored,
                    w_stored,
                    &act_ref,
                    &weights_f32[s],
                    Some((&raw_b, true, Some(store_dt))),
                );
                let out_storage = match store_dt {
                    FragmentDtype::F16 => BufferStorage::f16(),
                    FragmentDtype::Bf16 => BufferStorage::bf16(),
                };
                outputs.push((out_storage, m * n, expected));
            }
            TestEpilogue::BiasScaleF32 { bf16_bias } => {
                let raw_b = fill_f32(n, seed, 0.25);
                let (b_storage, ep_storage, b_bytes, b_ref) = if bf16_bias {
                    let words: Vec<u16> = raw_b
                        .iter()
                        .map(|&v| poot_tensor::float::f32_to_bf16(v))
                        .collect();
                    let dec: Vec<f32> = words
                        .iter()
                        .map(|&u| poot_tensor::float::bf16_to_f32(u))
                        .collect();
                    (
                        BufferStorage::bf16_packed(),
                        Some(BufferStorage::bf16_packed()),
                        encode_u32_bytes(&pack_u16_pairs(&words)),
                        dec,
                    )
                } else {
                    (BufferStorage::f32(), None, encode_f32_bytes(&raw_b), raw_b)
                };
                extra_reads.push((b_storage, b_bytes));
                epilogues.push(Some(bias_scale_epilogue(m, n, ep_storage)));
                let expected = host_sibling_ref(
                    m,
                    k,
                    n,
                    precision,
                    act_stored,
                    w_stored,
                    &act_ref,
                    &weights_f32[s],
                    Some((&b_ref, false, None)),
                );
                outputs.push((BufferStorage::f32(), m * n, expected));
            }
        }
    }

    let wg_lanes = tiling.workgroup_lanes();
    let default_meta = vec![
        k as u32,
        m as u32,
        total_tiles as u32,
        0u32,
        total_tiles as u32,
    ];
    let spec = SiblingTiledSpec {
        m_rows: m,
        k,
        ns: ns.to_vec(),
        weights: weights_spec,
        schedule,
        precision,
        activation_stored: act_stored,
        epilogues,
        combined: None,
        grid: [(total_tiles * wg_lanes) as u32, 1, 1],
        meta: default_meta,
    };
    let generated = generate(
        &KernelRequest::Contraction(ContractionSpec::SiblingTiled(spec.clone())),
        caps,
        &LIMITS,
    )
    .expect("generate SiblingTiled");
    generated.body.verify().expect("body.verify()");

    Fixture {
        spec,
        body: generated.body,
        act_storage,
        act_bytes,
        extra_reads,
        outputs,
        total_tiles,
    }
}

fn interp_buffer_from(storage: BufferStorage, param_ty: &Ty, bytes: &[u8]) -> InterpBuffer {
    match storage.element() {
        ElementKind::F32 => InterpBuffer::from_f32s(&decode_f32_bytes(bytes)),
        ElementKind::I32 => {
            let words = bytes_to_u32_words(bytes);
            if matches!(param_ty, Ty::Ref { pointee, .. } if matches!(pointee.as_ref(), Ty::Slice(elem) if **elem == Ty::I32))
            {
                let signed: Vec<i32> = words.into_iter().map(|w| w as i32).collect();
                InterpBuffer::from_i32s(&signed)
            } else {
                InterpBuffer::from_u32s(&words)
            }
        }
        ElementKind::F16 => InterpBuffer::from_halves(Ty::F16, &decode_f16_bytes(bytes)),
        ElementKind::Bf16 => InterpBuffer::from_halves(Ty::BF16, &decode_bf16_bytes(bytes)),
        other => panic!("unexpected interp storage element {other:?}"),
    }
}

fn interp_output_buffer(storage: BufferStorage, elems: usize) -> InterpBuffer {
    match storage.element() {
        ElementKind::F32 => InterpBuffer::from_f32s(&vec![-999.0f32; elems]),
        ElementKind::F16 => InterpBuffer::from_halves(Ty::F16, &vec![-999.0f32; elems]),
        ElementKind::Bf16 => InterpBuffer::from_halves(Ty::BF16, &vec![-999.0f32; elems]),
        other => panic!("unexpected output storage element {other:?}"),
    }
}

fn interp_output_as_f32(storage: BufferStorage, buf: &InterpBuffer) -> Vec<f32> {
    match storage.element() {
        ElementKind::F32 => buf.to_f32s().unwrap(),
        ElementKind::F16 | ElementKind::Bf16 => buf.to_halves().unwrap(),
        other => panic!("unexpected interp output element {other:?}"),
    }
}

fn run_interp_fixture(label: &str, fx: &Fixture, x_groups_cap: usize, chunks: usize) {
    let mut out_bufs: Vec<InterpBuffer> = fx
        .outputs
        .iter()
        .map(|&(storage, elems, _)| interp_output_buffer(storage, elems))
        .collect();
    let total = fx.total_tiles;
    let chunk_size = total.div_ceil(chunks.max(1));
    let mut start = 0usize;
    while start < total {
        let end = (start + chunk_size).min(total);
        let chunk_tiles = end - start;
        let x_groups = chunk_tiles.min(x_groups_cap.max(1));
        let y_groups = chunk_tiles.div_ceil(x_groups);
        let mut meta = fx.spec.meta.clone();
        meta[2] = x_groups as u32;
        meta[3] = start as u32;
        meta[4] = end as u32;
        // Binding order: [act, extra_reads.., meta, side_out_1.., out_0].
        // Local 0 is the unit return place; parameters start at local 1.
        let mut args: Vec<InterpBuffer> = Vec::new();
        args.push(interp_buffer_from(
            fx.act_storage,
            &fx.body.locals[1].ty,
            &fx.act_bytes,
        ));
        for (idx, (storage, bytes)) in fx.extra_reads.iter().enumerate() {
            args.push(interp_buffer_from(
                *storage,
                &fx.body.locals[2 + idx].ty,
                bytes,
            ));
        }
        args.push(InterpBuffer::from_u32s(&meta));
        let mut temp_outs: Vec<InterpBuffer> = Vec::with_capacity(out_bufs.len());
        std::mem::swap(&mut temp_outs, &mut out_bufs);
        let mut iter = temp_outs.into_iter();
        let primary = iter.next().unwrap();
        let sides: Vec<InterpBuffer> = iter.collect();
        let side_start = args.len();
        args.extend(sides);
        let primary_idx = args.len();
        args.push(primary);

        let workgroups = [x_groups as u32, y_groups as u32, 1];
        interp_run(&fx.body, workgroups, &mut args)
            .unwrap_or_else(|e| panic!("{label}: interp failed: {e}"));

        let mut drained: Vec<Option<InterpBuffer>> = args.into_iter().map(Some).collect();
        out_bufs.push(drained[primary_idx].take().unwrap());
        for i in 0..(fx.outputs.len() - 1) {
            out_bufs.push(drained[side_start + i].take().unwrap());
        }
        start = end;
    }

    for (s, (buf, &(st, _, ref expected))) in out_bufs.iter().zip(fx.outputs.iter()).enumerate() {
        let got = interp_output_as_f32(st, buf);
        let tol = if st.element() != ElementKind::F32 {
            2e-3
        } else {
            1e-4
        };
        assert_tier2_close(&format!("{label} sibling[{s}]"), &got, expected, tol, 1e-4);
    }
}

/// SC-002 (`poot-kernel-ir::interp`): ragged `N_i` (including `N = 4` and `N = 32`), Dense (`F32`, `BF16`,
/// `F16`) and Packed (`Q8_0`, `Q4_K`), `Exact` and `Narrow(F16)` / `Narrow(Bf16)`, `activation_stored = None`
/// / `Some(F16)` / `Some(Bf16)`, per-sibling epilogues including independent narrow `F16` output store,
/// 2-D folded grids, and watchdog chunked `[tile_offset, tile_end)` dispatches.
#[test]
fn sibling_tiled_interp_parity() {
    let rocm_caps = default_caps_for(Backend::AmdGcn(AmdArch::gfx1151()));
    let wgpu_caps = wgpu_rdna3_igpu();

    // 1. Dense BF16 ragged [70, 4] at ragged M = 37, K = 64: Narrow(F16), F16 activation_stored,
    //    sibling 0 = bias + SiLU + narrow F16 store, sibling 1 = bare F32 store, 2D folded + 2 chunks.
    let fx = build_fixture(
        &rocm_caps,
        37,
        64,
        &[70, 4],
        TestWeightKind::DenseBf16,
        OperandPrecision::Narrow(FragmentDtype::F16),
        Some(FragmentDtype::F16),
        &[
            TestEpilogue::BiasSiluNarrow(FragmentDtype::F16),
            TestEpilogue::None,
        ],
        true,
    );
    run_interp_fixture("dense_bf16_narrow_f16_stored", &fx, 2, 2);

    // 2. Dense F16 ragged [64, 32, 4] at M = 21, K = 64: Narrow(Bf16), BF16 activation_stored,
    //    mixed epilogues (BF16 widened bias + SiLU, bare, F32 bias + scale).
    let fx = build_fixture(
        &rocm_caps,
        21,
        64,
        &[64, 32, 4],
        TestWeightKind::DenseF16,
        OperandPrecision::Narrow(FragmentDtype::Bf16),
        Some(FragmentDtype::Bf16),
        &[
            TestEpilogue::BiasSiluF32 { bf16_bias: true },
            TestEpilogue::None,
            TestEpilogue::BiasScaleF32 { bf16_bias: false },
        ],
        true,
    );
    run_interp_fixture("dense_f16_narrow_bf16_stored", &fx, 3, 2);

    // 3. Dense F32 ragged [35, 4] at M = 19, K = 64: Exact on SPIR-V caps.
    let fx = build_fixture(
        &wgpu_caps,
        19,
        64,
        &[35, 4],
        TestWeightKind::DenseF32,
        OperandPrecision::Exact,
        None,
        &[
            TestEpilogue::BiasScaleF32 { bf16_bias: false },
            TestEpilogue::None,
        ],
        true,
    );
    run_interp_fixture("dense_f32_exact_wgpu_caps", &fx, 2, 1);

    // 4. Packed Q8_0 ragged [64, 32, 4] at M = 20, K = 128: Exact and Narrow(F16) with F16 activation.
    for (label, prec, act_s) in [
        ("q8_0_exact", OperandPrecision::Exact, None),
        (
            "q8_0_narrow_f16",
            OperandPrecision::Narrow(FragmentDtype::F16),
            Some(FragmentDtype::F16),
        ),
    ] {
        let fx = build_fixture(
            &rocm_caps,
            20,
            128,
            &[64, 32, 4],
            TestWeightKind::Packed(WeightFormat::Q8_0),
            prec,
            act_s,
            &[
                TestEpilogue::BiasSiluF32 { bf16_bias: true },
                TestEpilogue::None,
                TestEpilogue::BiasScaleF32 { bf16_bias: false },
            ],
            true,
        );
        run_interp_fixture(label, &fx, 2, 2);
    }

    // 5. Packed Q4_K ragged [64, 32, 4] at M = 18, K = 256: Exact and Narrow(F16) with F16 activation.
    for (label, prec, act_s) in [
        ("q4_k_exact", OperandPrecision::Exact, None),
        (
            "q4_k_narrow_f16",
            OperandPrecision::Narrow(FragmentDtype::F16),
            Some(FragmentDtype::F16),
        ),
    ] {
        let fx = build_fixture(
            &rocm_caps,
            18,
            256,
            &[64, 32, 4],
            TestWeightKind::Packed(WeightFormat::Q4_K),
            prec,
            act_s,
            &[
                TestEpilogue::BiasSiluNarrow(FragmentDtype::F16),
                TestEpilogue::None,
                TestEpilogue::BiasScaleF32 { bf16_bias: false },
            ],
            true,
        );
        run_interp_fixture(label, &fx, 2, 2);
    }

    // 6. Grouped PackedIndexed Q6_K (Combined SwiGLU -> F16 and Separate [64, 32] with NaN invalid rows).
    //    `poot-kernel-ir::interp` executes scalar `RegisterTiled` bodies (`force_scalar = true`);
    //    `FragmentTiled` WMMA bodies run on real hardware in `sibling_tiled_vulkan_parity` and
    //    `sibling_tiled_rocm_parity`.
    let fx_comb = build_packed_indexed_fixture(
        &rocm_caps,
        9,
        4,
        4,
        256,
        &[64, 64],
        WeightFormat::Q6_K,
        OperandPrecision::Narrow(FragmentDtype::F16),
        Some(FragmentDtype::F16),
        Some(Some(FragmentDtype::F16)),
        true,
    );
    run_interp_fixture("packed_indexed_q6_k_combined_frag_f16", &fx_comb, 2, 2);

    let fx_sep = build_packed_indexed_fixture(
        &rocm_caps,
        9,
        4,
        4,
        256,
        &[64, 32],
        WeightFormat::Q4_K,
        OperandPrecision::Exact,
        None,
        None,
        true,
    );
    run_interp_fixture("packed_indexed_q4_k_separate_exact", &fx_sep, 2, 2);
}

/// Compile `SiblingTiled` (`FragmentTiled` and `RegisterTiled`, Dense & Packed, with independent F16/F32
/// output stores) through `poot-codegen` for `SpirvVulkan`, `AmdGcn(gfx1151)`, and `Nvptx`.
#[test]
fn sibling_tiled_codegen_all_backends() {
    let dir = work_dir("sibling_tiled_codegen");
    let cases = [
        (
            "vulkan_dense_frag",
            vulkan_rdna3_igpu(),
            CodegenTarget::SpirvVulkan,
            TestWeightKind::DenseBf16,
            OperandPrecision::Narrow(FragmentDtype::F16),
            Some(FragmentDtype::F16),
            &[256usize, 4][..],
            256usize,
        ),
        (
            "vulkan_q8_0_frag",
            vulkan_rdna3_igpu(),
            CodegenTarget::SpirvVulkan,
            TestWeightKind::Packed(WeightFormat::Q8_0),
            OperandPrecision::Narrow(FragmentDtype::F16),
            Some(FragmentDtype::F16),
            &[128usize, 32, 4][..],
            256usize,
        ),
        (
            "rocm_dense_frag",
            default_caps_for(Backend::AmdGcn(AmdArch::gfx1151())),
            CodegenTarget::AmdGcn(AmdArch::gfx1151()),
            TestWeightKind::DenseBf16,
            OperandPrecision::Narrow(FragmentDtype::F16),
            Some(FragmentDtype::F16),
            &[256usize, 4][..],
            256usize,
        ),
        (
            "rocm_q4_k_frag",
            default_caps_for(Backend::AmdGcn(AmdArch::gfx1151())),
            CodegenTarget::AmdGcn(AmdArch::gfx1151()),
            TestWeightKind::Packed(WeightFormat::Q4_K),
            OperandPrecision::Narrow(FragmentDtype::F16),
            Some(FragmentDtype::F16),
            &[128usize, 32, 4][..],
            256usize,
        ),
        (
            "nvptx_dense_frag",
            {
                let mut c = default_caps_for(Backend::Nvptx);
                c.matrix_units = Queried::Known(poot_target::MatrixUnits::nvidia((8, 0)));
                c
            },
            CodegenTarget::Nvptx,
            TestWeightKind::DenseBf16,
            OperandPrecision::Narrow(FragmentDtype::F16),
            Some(FragmentDtype::F16),
            &[128usize, 4][..],
            256usize,
        ),
    ];

    for (label, caps, target, wkind, prec, act_s, ns, k) in cases {
        let ep_modes: Vec<TestEpilogue> = ns
            .iter()
            .enumerate()
            .map(|(i, _)| {
                if i == 0 {
                    TestEpilogue::BiasSiluNarrow(FragmentDtype::F16)
                } else {
                    TestEpilogue::None
                }
            })
            .collect();
        let fx = build_fixture(&caps, 64, k, ns, wkind, prec, act_s, &ep_modes, false);
        let out = artifact_path(&dir, label, target);
        codegen_compile(&fx.body, target, &out)
            .unwrap_or_else(|e| panic!("{label}: codegen failed: {e:?}"));
    }

    // Grouped PackedIndexed Combined SwiGLU -> F16 across SpirvVulkan, AmdGcn(gfx1151), and Nvptx.
    for (label, caps, target) in [
        (
            "vulkan_q6_k_indexed_combined",
            vulkan_rdna3_igpu(),
            CodegenTarget::SpirvVulkan,
        ),
        (
            "rocm_q6_k_indexed_combined",
            default_caps_for(Backend::AmdGcn(AmdArch::gfx1151())),
            CodegenTarget::AmdGcn(AmdArch::gfx1151()),
        ),
        (
            "nvptx_q6_k_indexed_combined",
            {
                let mut c = default_caps_for(Backend::Nvptx);
                c.matrix_units = Queried::Known(poot_target::MatrixUnits::nvidia((8, 0)));
                c
            },
            CodegenTarget::Nvptx,
        ),
    ] {
        let fx = build_packed_indexed_fixture(
            &caps,
            16,
            4,
            4,
            256,
            &[64, 64],
            WeightFormat::Q6_K,
            OperandPrecision::Narrow(FragmentDtype::F16),
            Some(FragmentDtype::F16),
            Some(Some(FragmentDtype::F16)),
            false,
        );
        let out = artifact_path(&dir, label, target);
        codegen_compile(&fx.body, target, &out)
            .unwrap_or_else(|e| panic!("{label}: codegen failed: {e:?}"));
    }
}

/// SC-002 (wgpu): real GPU execution via `WgpuContext` (`open_or_skip`), testing Dense `BF16` & `F16` and
/// Packed `Q8_0` & `Q4_K` across ragged `N_i` (`N = 4`, `N = 32`), `Exact` & `Narrow`, and per-sibling
/// epilogues.
#[test]
fn sibling_tiled_wgpu_parity() {
    use poot_wgpu_runtime::WgpuContext;
    let Some(ctx) = poot_runtime_common::device_skip::open_or_skip(
        poot_runtime_common::DeviceBackend::Wgpu,
        WgpuContext::new(),
    ) else {
        return;
    };
    let caps = wgpu_rdna3_igpu();
    let dir = work_dir("sibling_tiled_wgpu");

    let run_case = |label: &str, fx: &Fixture, chunks: usize| {
        let out_path = artifact_path(&dir, label, CodegenTarget::SpirvVulkan);
        let artifact = compile_kernel(&fx.body, Backend::SpirvVulkan, &out_path)
            .unwrap_or_else(|e| panic!("{label}: compile: {e:?}"));
        let kernel = kernel_handle(&fx.body, &artifact).unwrap();

        let upload = |role: BufferRole, storage: BufferStorage, bytes: &[u8]| {
            let elems = bytes.len() / storage.element().byte_width();
            let buf = ctx.alloc_storage(role, storage, elems).unwrap();
            ctx.write_with(&buf, 0, bytes.len(), &mut |range, dst| {
                dst.copy_from_slice(&bytes[range]);
            })
            .unwrap();
            buf
        };

        let act_buf = upload(BufferRole::Input, fx.act_storage, &fx.act_bytes);
        let read_bufs: Vec<_> = fx
            .extra_reads
            .iter()
            .map(|(st, bytes)| upload(BufferRole::Input, *st, bytes))
            .collect();
        let out_bufs: Vec<_> = fx
            .outputs
            .iter()
            .map(|&(st, elems, _)| {
                let bytes = vec![0xA5u8; elems * st.element().byte_width()];
                upload(BufferRole::Output, st, &bytes)
            })
            .collect();

        let total = fx.total_tiles;
        let chunk_size = total.div_ceil(chunks.max(1));
        let mut start = 0usize;
        while start < total {
            let end = (start + chunk_size).min(total);
            let chunk_tiles = end - start;
            let mut meta = fx.spec.meta.clone();
            meta[2] = chunk_tiles as u32;
            meta[3] = start as u32;
            meta[4] = end as u32;
            let meta_buf = upload(
                BufferRole::Input,
                BufferStorage::i32(),
                &encode_u32_bytes(&meta),
            );
            let mut reads_and_sides: Vec<&_> = Vec::new();
            reads_and_sides.push(&act_buf);
            for b in &read_bufs {
                reads_and_sides.push(b);
            }
            reads_and_sides.push(&meta_buf);
            for b in &out_bufs[1..] {
                reads_and_sides.push(b);
            }
            let grid = [chunk_tiles as u32 * fx.body.workgroup_size[0], 1, 1];
            ctx.submit_once(
                label,
                &kernel,
                fx.body.workgroup_size,
                grid,
                &reads_and_sides,
                &out_bufs[0],
            )
            .unwrap_or_else(|e| panic!("{label}: wgpu dispatch: {e}"));
            start = end;
        }

        for (s, (buf, &(st, elems, ref expected))) in
            out_bufs.iter().zip(fx.outputs.iter()).enumerate()
        {
            let mut bytes = vec![0u8; elems * st.element().byte_width()];
            ctx.read_bytes(buf, &mut bytes).unwrap();
            let got = match st.element() {
                ElementKind::F32 => decode_f32_bytes(&bytes),
                ElementKind::F16 => decode_f16_bytes(&bytes),
                ElementKind::Bf16 => decode_bf16_bytes(&bytes),
                other => panic!("unexpected element {other:?}"),
            };
            assert_tier2_close(&format!("wgpu {label}[{s}]"), &got, expected, 2e-3, 1e-3);
        }
    };

    // 1. Dense BF16 [70, 4] at M = 69, K = 128, Exact, with BF16 bias + SiLU on sibling 0.
    let fx = build_fixture(
        &caps,
        69,
        128,
        &[70, 4],
        TestWeightKind::DenseBf16,
        OperandPrecision::Exact,
        None,
        &[
            TestEpilogue::BiasSiluF32 { bf16_bias: true },
            TestEpilogue::None,
        ],
        true,
    );
    run_case("dense_bf16_exact", &fx, 2);

    // 2. Dense F16 [64, 32, 4] at M = 48, K = 128, Narrow(F16), scalar RegisterTiled.
    let fx = build_fixture(
        &caps,
        48,
        128,
        &[64, 32, 4],
        TestWeightKind::DenseF16,
        OperandPrecision::Narrow(FragmentDtype::F16),
        None,
        &[
            TestEpilogue::BiasSiluF32 { bf16_bias: false },
            TestEpilogue::None,
            TestEpilogue::BiasScaleF32 { bf16_bias: false },
        ],
        true,
    );
    run_case("dense_f16_narrow", &fx, 1);

    // 3. Packed Q8_0 [64, 32, 4] at M = 48, K = 128, Exact.
    let fx = build_fixture(
        &caps,
        48,
        128,
        &[64, 32, 4],
        TestWeightKind::Packed(WeightFormat::Q8_0),
        OperandPrecision::Exact,
        None,
        &[
            TestEpilogue::BiasSiluF32 { bf16_bias: false },
            TestEpilogue::None,
            TestEpilogue::BiasScaleF32 { bf16_bias: false },
        ],
        true,
    );
    run_case("packed_q8_0_exact", &fx, 2);

    // 4. Packed Q4_K [64, 32, 4] at M = 48, K = 256, Exact.
    let fx = build_fixture(
        &caps,
        48,
        256,
        &[64, 32, 4],
        TestWeightKind::Packed(WeightFormat::Q4_K),
        OperandPrecision::Exact,
        None,
        &[
            TestEpilogue::BiasSiluF32 { bf16_bias: true },
            TestEpilogue::None,
            TestEpilogue::BiasScaleF32 { bf16_bias: false },
        ],
        true,
    );
    run_case("packed_q4_k_exact", &fx, 1);

    // 5. Grouped PackedIndexed Q6_K Combined SwiGLU -> F32 (Exact scalar RegisterTiled on wgpu).
    let fx = build_packed_indexed_fixture(
        &caps,
        12,
        4,
        4,
        256,
        &[64, 64],
        WeightFormat::Q6_K,
        OperandPrecision::Exact,
        None,
        Some(None),
        true,
    );
    run_case("wgpu_q6_k_indexed_combined_exact", &fx, 2);
}

/// SC-002 (raw Vulkan with `POOT_VULKAN_VALIDATION=1`): `FragmentTiled` (cooperative matrix F16) and
/// `RegisterTiled` (`Exact`) across ragged `N_i` (`[256, 4]` and `[128, 32, 4]`), `activation_stored = Some(F16)`,
/// Dense `BF16` & `F16`, Packed `Q8_0` & `Q4_K`, per-sibling epilogues including independent narrow `F16`
/// output store alongside `F32`, and chunked `[tile_offset, tile_end)` dispatches.
#[test]
fn sibling_tiled_vulkan_parity() {
    use poot_vulkan_runtime::VulkanContext;
    let Some(ctx) = poot_runtime_common::device_skip::open_or_skip(
        poot_runtime_common::DeviceBackend::Wgpu,
        VulkanContext::new(),
    ) else {
        return;
    };
    let caps = vulkan_rdna3_igpu();
    let dir = work_dir("sibling_tiled_vulkan");

    let run_case = |label: &str, fx: &Fixture, chunks: usize| {
        let out_path = artifact_path(&dir, label, CodegenTarget::SpirvVulkan);
        let artifact = compile_kernel(&fx.body, Backend::SpirvVulkan, &out_path)
            .unwrap_or_else(|e| panic!("{label}: compile: {e:?}"));
        let kernel = kernel_handle(&fx.body, &artifact).unwrap();

        let upload = |role: BufferRole, storage: BufferStorage, bytes: &[u8]| {
            let elems = bytes.len() / storage.element().byte_width();
            let buf = ctx.alloc_storage(role, storage, elems).unwrap();
            buf.write_with(0, bytes.len(), &mut |range, dst| {
                dst.copy_from_slice(&bytes[range]);
            })
            .unwrap();
            buf
        };

        let act_buf = upload(BufferRole::Input, fx.act_storage, &fx.act_bytes);
        let read_bufs: Vec<_> = fx
            .extra_reads
            .iter()
            .map(|(st, bytes)| upload(BufferRole::Input, *st, bytes))
            .collect();
        let out_bufs: Vec<_> = fx
            .outputs
            .iter()
            .map(|&(st, elems, _)| {
                let bytes = vec![0xA5u8; elems * st.element().byte_width()];
                upload(BufferRole::Output, st, &bytes)
            })
            .collect();

        let total = fx.total_tiles;
        let chunk_size = total.div_ceil(chunks.max(1));
        let mut start = 0usize;
        while start < total {
            let end = (start + chunk_size).min(total);
            let chunk_tiles = end - start;
            let mut meta = fx.spec.meta.clone();
            meta[2] = chunk_tiles as u32;
            meta[3] = start as u32;
            meta[4] = end as u32;
            let meta_buf = upload(
                BufferRole::Input,
                BufferStorage::i32(),
                &encode_u32_bytes(&meta),
            );
            let mut bindings: Vec<&_> = Vec::new();
            bindings.push(&act_buf);
            for b in &read_bufs {
                bindings.push(b);
            }
            bindings.push(&meta_buf);
            for b in &out_bufs[1..] {
                bindings.push(b);
            }
            bindings.push(&out_bufs[0]);
            let grid = [chunk_tiles as u32 * fx.body.workgroup_size[0], 1, 1];
            ctx.dispatch(&kernel, fx.body.workgroup_size, grid, &bindings)
                .unwrap_or_else(|e| panic!("{label}: vulkan dispatch: {e}"));
            start = end;
        }

        for (s, (buf, &(st, elems, ref expected))) in
            out_bufs.iter().zip(fx.outputs.iter()).enumerate()
        {
            let mut bytes = vec![0u8; elems * st.element().byte_width()];
            buf.read_bytes(&mut bytes).unwrap();
            let got = match st.element() {
                ElementKind::F32 => decode_f32_bytes(&bytes),
                ElementKind::F16 => decode_f16_bytes(&bytes),
                ElementKind::Bf16 => decode_bf16_bytes(&bytes),
                other => panic!("unexpected element {other:?}"),
            };
            let tol = if st.element() == ElementKind::F16 {
                5e-3
            } else {
                2e-3
            };
            assert_tier2_close(&format!("vulkan {label}[{s}]"), &got, expected, tol, 2e-3);
        }
    };

    // 1. Hyper-Connections shape: Dense BF16 [256, 4] at M = 133, K = 256, FragmentTiled F16,
    //    F16 activation_stored, sibling 0 = bias + SiLU + narrow F16 store, sibling 1 = bare F32 store,
    //    split across 2 watchdog chunks.
    let fx = build_fixture(
        &caps,
        133,
        256,
        &[256, 4],
        TestWeightKind::DenseBf16,
        OperandPrecision::Narrow(FragmentDtype::F16),
        Some(FragmentDtype::F16),
        &[
            TestEpilogue::BiasSiluNarrow(FragmentDtype::F16),
            TestEpilogue::None,
        ],
        false,
    );
    run_case("vk_hc_dense_bf16_frag_f16", &fx, 2);

    // 2. Dense F16 [128, 32, 4] at M = 69, K = 256, Exact RegisterTiled.
    let fx = build_fixture(
        &caps,
        69,
        256,
        &[128, 32, 4],
        TestWeightKind::DenseF16,
        OperandPrecision::Exact,
        None,
        &[
            TestEpilogue::BiasSiluF32 { bf16_bias: true },
            TestEpilogue::None,
            TestEpilogue::BiasScaleF32 { bf16_bias: false },
        ],
        true,
    );
    run_case("vk_dense_f16_exact", &fx, 1);

    // 3. GDN-style Packed Q8_0 [128, 32, 4] at M = 131, K = 256, FragmentTiled F16 + F16 activation.
    let fx = build_fixture(
        &caps,
        131,
        256,
        &[128, 32, 4],
        TestWeightKind::Packed(WeightFormat::Q8_0),
        OperandPrecision::Narrow(FragmentDtype::F16),
        Some(FragmentDtype::F16),
        &[
            TestEpilogue::BiasSiluF32 { bf16_bias: true },
            TestEpilogue::None,
            TestEpilogue::BiasScaleF32 { bf16_bias: false },
        ],
        false,
    );
    run_case("vk_q8_0_frag_f16", &fx, 2);

    // 4. Packed Q4_K [128, 32, 4] at M = 97, K = 256, FragmentTiled F16 + F32 activation.
    let fx = build_fixture(
        &caps,
        97,
        256,
        &[128, 32, 4],
        TestWeightKind::Packed(WeightFormat::Q4_K),
        OperandPrecision::Narrow(FragmentDtype::F16),
        None,
        &[
            TestEpilogue::BiasSiluNarrow(FragmentDtype::F16),
            TestEpilogue::None,
            TestEpilogue::BiasScaleF32 { bf16_bias: false },
        ],
        false,
    );
    run_case("vk_q4_k_frag_f16", &fx, 1);

    // 5. Grouped PackedIndexed Q6_K Combined SwiGLU -> F16 and Separate [64, 32] (FragmentTiled F16 + F16 act).
    let fx = build_packed_indexed_fixture(
        &caps,
        17,
        4,
        4,
        256,
        &[64, 64],
        WeightFormat::Q6_K,
        OperandPrecision::Narrow(FragmentDtype::F16),
        Some(FragmentDtype::F16),
        Some(Some(FragmentDtype::F16)),
        false,
    );
    run_case("vk_q6_k_indexed_combined_frag_f16", &fx, 2);

    let fx = build_packed_indexed_fixture(
        &caps,
        17,
        4,
        4,
        256,
        &[64, 32],
        WeightFormat::Q6_K,
        OperandPrecision::Narrow(FragmentDtype::F16),
        Some(FragmentDtype::F16),
        None,
        false,
    );
    run_case("vk_q6_k_indexed_separate_frag_f16", &fx, 2);
}

/// SC-002 (ROCm `gfx1151`): `FragmentTiled` (RDNA3 WMMA `F16` and `BF16`) and `RegisterTiled` (`Exact`)
/// across ragged `N_i` (`[256, 4]` and `[128, 32, 4]`), `activation_stored = Some(F16)` / `Some(Bf16)`,
/// Dense `BF16` & `F16`, Packed `Q8_0` & `Q4_K`, per-sibling epilogues including independent narrow `F16`
/// output store alongside `F32`, and chunked `[tile_offset, tile_end)` dispatches.
#[test]
fn sibling_tiled_rocm_parity() {
    use poot_rocm_runtime::{KernargSlot, RocmContext, RocmError};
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
    let arch = AmdArch::from_isa_name(ctx.isa_name(), ctx.wavefront()).expect("classify arch");
    let backend = Backend::AmdGcn(arch);
    let caps = default_caps_for(backend);
    let dir = work_dir("sibling_tiled_rocm");

    let run_case = |label: &str, fx: &Fixture, chunks: usize| {
        let out_path = artifact_path(&dir, label, CodegenTarget::AmdGcn(arch));
        let artifact = compile_kernel(&fx.body, backend, &out_path)
            .unwrap_or_else(|e| panic!("{label}: compile: {e}"));
        let compiled = kernel_handle(&fx.body, &artifact).unwrap();
        let module = ctx.load_hsaco(&compiled).unwrap();
        let kernel = ctx.lookup_kernel(&module, compiled.entry_point()).unwrap();

        let upload = |role: BufferRole, storage: BufferStorage, bytes: &[u8]| {
            let elems = bytes.len() / storage.element().byte_width();
            let buf = ctx.allocate(role, storage, elems).unwrap();
            ctx.write_with(&buf, 0, bytes.len(), &mut |range, dst| {
                dst.copy_from_slice(&bytes[range]);
            })
            .unwrap();
            buf
        };

        let act_buf = upload(BufferRole::Input, fx.act_storage, &fx.act_bytes);
        let read_bufs: Vec<_> = fx
            .extra_reads
            .iter()
            .map(|(st, bytes)| upload(BufferRole::Input, *st, bytes))
            .collect();
        let out_bufs: Vec<_> = fx
            .outputs
            .iter()
            .map(|&(st, elems, _)| {
                let bytes = vec![0xA5u8; elems * st.element().byte_width()];
                upload(BufferRole::Output, st, &bytes)
            })
            .collect();

        let mut elements: Vec<ElementKind> = Vec::new();
        elements.push(fx.act_storage.element());
        for (st, _) in &fx.extra_reads {
            elements.push(st.element());
        }
        elements.push(ElementKind::I32);
        for &(st, _, _) in &fx.outputs[1..] {
            elements.push(st.element());
        }
        elements.push(fx.outputs[0].0.element());

        let total = fx.total_tiles;
        let chunk_size = total.div_ceil(chunks.max(1));
        let mut start = 0usize;
        while start < total {
            let end = (start + chunk_size).min(total);
            let chunk_tiles = end - start;
            let mut meta = fx.spec.meta.clone();
            meta[2] = chunk_tiles as u32;
            meta[3] = start as u32;
            meta[4] = end as u32;
            let meta_buf = upload(
                BufferRole::Input,
                BufferStorage::i32(),
                &encode_u32_bytes(&meta),
            );
            let mut buffers: Vec<&_> = Vec::new();
            buffers.push(&act_buf);
            for b in &read_bufs {
                buffers.push(b);
            }
            buffers.push(&meta_buf);
            for b in &out_bufs[1..] {
                buffers.push(b);
            }
            buffers.push(&out_bufs[0]);

            let slots: Vec<_> = buffers
                .iter()
                .map(|b| KernargSlot::at_base(b, b.elem_count() as u64))
                .collect();
            let kernarg = ctx.bind_kernarg(&kernel, &slots).unwrap();
            let wg = fx.body.workgroup_size[0];
            ctx.dispatch(
                &kernel,
                &kernarg,
                &elements,
                (chunk_tiles as u32 * wg, 1, 1),
                (wg, 1, 1),
            )
            .unwrap_or_else(|e| panic!("{label}: rocm dispatch: {e}"));
            start = end;
        }

        for (s, (buf, &(st, elems, ref expected))) in
            out_bufs.iter().zip(fx.outputs.iter()).enumerate()
        {
            let mut bytes = vec![0u8; elems * st.element().byte_width()];
            ctx.read_bytes(buf, &mut bytes).unwrap();
            let got = match st.element() {
                ElementKind::F32 => decode_f32_bytes(&bytes),
                ElementKind::F16 => decode_f16_bytes(&bytes),
                ElementKind::Bf16 => decode_bf16_bytes(&bytes),
                other => panic!("unexpected element {other:?}"),
            };
            let tol = if st.element() == ElementKind::F32 {
                2e-3
            } else {
                5e-3
            };
            assert_tier2_close(&format!("rocm {label}[{s}]"), &got, expected, tol, 2e-3);
        }
    };

    // 1. Hyper-Connections shape: Dense BF16 [256, 4] at M = 133, K = 256, FragmentTiled F16 + F16 act,
    //    sibling 0 = bias + SiLU + F16 store, sibling 1 = bare F32 store, 2 chunks.
    let fx = build_fixture(
        &caps,
        133,
        256,
        &[256, 4],
        TestWeightKind::DenseBf16,
        OperandPrecision::Narrow(FragmentDtype::F16),
        Some(FragmentDtype::F16),
        &[
            TestEpilogue::BiasSiluNarrow(FragmentDtype::F16),
            TestEpilogue::None,
        ],
        false,
    );
    run_case("rocm_hc_dense_bf16_frag_f16", &fx, 2);

    // 2. Dense BF16 [128, 32, 4] at M = 97, K = 256, FragmentTiled BF16 + BF16 act.
    let fx = build_fixture(
        &caps,
        97,
        256,
        &[128, 32, 4],
        TestWeightKind::DenseBf16,
        OperandPrecision::Narrow(FragmentDtype::Bf16),
        Some(FragmentDtype::Bf16),
        &[
            TestEpilogue::BiasSiluF32 { bf16_bias: true },
            TestEpilogue::None,
            TestEpilogue::BiasScaleF32 { bf16_bias: false },
        ],
        false,
    );
    run_case("rocm_dense_bf16_frag_bf16", &fx, 1);

    // 3. Dense F16 [128, 32, 4] at M = 69, K = 256, Exact RegisterTiled.
    let fx = build_fixture(
        &caps,
        69,
        256,
        &[128, 32, 4],
        TestWeightKind::DenseF16,
        OperandPrecision::Exact,
        None,
        &[
            TestEpilogue::BiasSiluF32 { bf16_bias: false },
            TestEpilogue::None,
            TestEpilogue::BiasScaleF32 { bf16_bias: false },
        ],
        true,
    );
    run_case("rocm_dense_f16_exact", &fx, 1);

    // 4. GDN-style Packed Q8_0 [128, 32, 4] at M = 131, K = 256, FragmentTiled F16 + F16 act.
    let fx = build_fixture(
        &caps,
        131,
        256,
        &[128, 32, 4],
        TestWeightKind::Packed(WeightFormat::Q8_0),
        OperandPrecision::Narrow(FragmentDtype::F16),
        Some(FragmentDtype::F16),
        &[
            TestEpilogue::BiasSiluF32 { bf16_bias: true },
            TestEpilogue::None,
            TestEpilogue::BiasScaleF32 { bf16_bias: false },
        ],
        false,
    );
    run_case("rocm_q8_0_frag_f16", &fx, 2);

    // 5. Packed Q4_K [128, 32, 4] at M = 97, K = 256, FragmentTiled F16 + F16 act + narrow F16 store.
    let fx = build_fixture(
        &caps,
        97,
        256,
        &[128, 32, 4],
        TestWeightKind::Packed(WeightFormat::Q4_K),
        OperandPrecision::Narrow(FragmentDtype::F16),
        Some(FragmentDtype::F16),
        &[
            TestEpilogue::BiasSiluNarrow(FragmentDtype::F16),
            TestEpilogue::None,
            TestEpilogue::BiasScaleF32 { bf16_bias: false },
        ],
        false,
    );
    run_case("rocm_q4_k_frag_f16", &fx, 1);

    // 6. Grouped PackedIndexed Q6_K Combined SwiGLU -> F16 and Separate [64, 32] (FragmentTiled F16 + F16 act).
    let fx = build_packed_indexed_fixture(
        &caps,
        17,
        4,
        4,
        256,
        &[64, 64],
        WeightFormat::Q6_K,
        OperandPrecision::Narrow(FragmentDtype::F16),
        Some(FragmentDtype::F16),
        Some(Some(FragmentDtype::F16)),
        false,
    );
    run_case("rocm_q6_k_indexed_combined_frag_f16", &fx, 2);

    let fx = build_packed_indexed_fixture(
        &caps,
        17,
        4,
        4,
        256,
        &[64, 32],
        WeightFormat::Q6_K,
        OperandPrecision::Narrow(FragmentDtype::F16),
        Some(FragmentDtype::F16),
        None,
        false,
    );
    run_case("rocm_q6_k_indexed_separate_frag_f16", &fx, 2);
}
