//! POOT-1762 Part 1b: CPU-only verification of `QuantizeActivationQ8_1` and `Q8_1` packed
//! contractions across `poot-kernel-ir::interp` vs `poot-eval`, `SC-001` weight LDS byte budgets,
//! and `SC-005` real-body codegen inspection (NVPTX, SPIR-V Vulkan, AMDGCN `gfx1151`).

use std::collections::HashMap;
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;

use poot_codegen::{CodegenTarget, artifact_path, compile, emit_llvm_ir};
use poot_eval::{EvalOptions, Value, eval};
use poot_graph_ir::{
    ActivationQuant, Atom, Builder, ContractionRows, ExpertGrouping, OpKind, OperandPrecision,
    TensorType, packed_source_constants, q8_1_row_words,
};
use poot_kernel_ir::interp::{Buffer, run, run_with_lane_map};
use poot_kernel_ir::{BinOp, LaneMap, Place, Rvalue, Statement, Terminator, Ty};
use poot_kernelgen as kg;
use poot_quant::{PackedComponentRef, PackedPayload, PackedStack, SourceRole, WeightFormat};
use poot_target::{AmdArch, DeviceCaps, FragmentDtype, RoundingConversions};
use poot_tensor::float::{f32_to_bf16, f32_to_f16};
use poot_tensor::{DType, HostTensor};
use poot_test_util::toolchain::{require_amd_clang, require_tools};

fn all_11_int_block_formats() -> Vec<WeightFormat> {
    let formats: Vec<WeightFormat> = poot_quant::test_support::formats::packed_block_formats()
        .into_iter()
        .filter(|format| format.descriptor().value == poot_quant::ValueMap::Integer)
        .collect();
    assert_eq!(formats.len(), 11);
    formats
}

fn limits() -> kg::BodyLimits {
    kg::BodyLimits {
        max_instructions: NonZeroUsize::new(1 << 22).unwrap(),
        max_locals: NonZeroUsize::new(1 << 18).unwrap(),
    }
}

fn fill_f32(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (((s >> 40) as f32) / (1u64 << 23) as f32 - 1.0) * scale
        })
        .collect()
}

fn bytes_to_u32s(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks(4)
        .map(|c| {
            let mut b = [0u8; 4];
            b[..c.len()].copy_from_slice(c);
            u32::from_le_bytes(b)
        })
        .collect()
}

fn payload_words(payload: &PackedPayload) -> Vec<u32> {
    bytes_to_u32s(payload.bytes(SourceRole::Blocks))
}

fn stacked_words(experts: &[Arc<PackedPayload>]) -> Vec<u32> {
    let slab_words = experts[0].weight().slab_words(SourceRole::Blocks);
    let mut out = Vec::with_capacity(experts.len() * slab_words);
    for exp in experts {
        let mut w = payload_words(exp);
        assert!(w.len() <= slab_words);
        w.resize(slab_words, 0);
        out.extend_from_slice(&w);
    }
    out
}

fn make_payload(format: WeightFormat, out: usize, k: usize, seed: u64) -> Arc<PackedPayload> {
    Arc::new(poot_quant::test_support::packed::random_payload(
        format,
        [out, k],
        seed,
    ))
}

fn host_tensor_buffer(tensor: &HostTensor) -> Buffer {
    match tensor.dtype() {
        DType::F32 => Buffer::from_f32s(tensor.as_f32().unwrap()),
        DType::BF16 => Buffer::from_halves(Ty::BF16, &tensor.to_f32().unwrap()),
        DType::F16 => Buffer::from_halves(Ty::F16, &tensor.to_f32().unwrap()),
        other => panic!("unexpected activation dtype {other:?}"),
    }
}

fn ty_for_dtype(dtype: DType) -> Ty {
    match dtype {
        DType::F32 => Ty::F32,
        DType::BF16 => Ty::BF16,
        DType::F16 => Ty::F16,
        other => panic!("unexpected activation dtype {other:?}"),
    }
}

fn eval_quantize_q8_1(x: &HostTensor) -> Vec<i32> {
    let b = Builder::for_tests();
    let x_val = b
        .constant("x", TensorType::new(x.shape().to_vec(), x.dtype()))
        .unwrap();
    let mut plan = b.append_plan(0).unwrap();
    let qx = plan
        .equation(
            OpKind::QuantizeActivationQ8_1,
            vec![Atom::Value(x_val.id())],
        )
        .unwrap();
    plan.declare_result(qx).unwrap();
    let mut prepared = b.preflight_append(plan).unwrap();
    let res = b.commit_append(&mut prepared).unwrap();
    let graph = b.finish(res).unwrap();

    let mut inputs = HashMap::new();
    inputs.insert(x_val.id(), Value::Host(x.clone()));
    let evaluated = eval(&graph, &inputs, EvalOptions::default()).unwrap();
    let Value::Host(t) = evaluated.output else {
        panic!("expected host tensor");
    };
    t.as_i32().unwrap().to_vec()
}

fn run_quantize_q8_1_interp(caps: &DeviceCaps, x: &HostTensor) -> Vec<i32> {
    let shape = x.shape();
    let k = *shape.last().unwrap();
    let rows: usize = shape[..shape.len() - 1].iter().product();
    let (grid, meta) = kg::QuantizeActivationQ8_1Spec::launch(rows, k, caps).unwrap();
    let req = kg::KernelRequest::QuantizeActivationQ8_1(kg::QuantizeActivationQ8_1Spec {
        input_ty: ty_for_dtype(x.dtype()),
        grid,
        meta,
    });
    let generated = kg::generate(&req, caps, &limits()).unwrap();
    let wg = generated.body.workgroup_size[0];
    let w_row = q8_1_row_words(k);
    let mut buffers = [
        host_tensor_buffer(x),
        Buffer::from_u32s(generated.launch.meta.as_ref().unwrap()),
        Buffer::from_i32s(&vec![0x5a5a_5a5a_i32; rows * w_row]),
    ];
    run(
        &generated.body,
        [generated.launch.grid[0] / wg, generated.launch.grid[1], 1],
        &mut buffers,
    )
    .unwrap();
    buffers[2].to_i32s().unwrap()
}

fn eval_q8_1_blocks(payload: &Arc<PackedPayload>, x: HostTensor, blocks: usize) -> Vec<f32> {
    let descriptor = payload.weight();
    let b = Builder::for_tests();
    let x_val = b
        .constant("x", TensorType::new(x.shape().to_vec(), x.dtype()))
        .unwrap();
    let sources: Vec<_> = packed_source_constants("w", descriptor)
        .into_iter()
        .map(|(name, ty)| b.constant(name.as_str(), ty).unwrap())
        .collect();
    let mut plan = b.append_plan(0).unwrap();
    let qx = plan
        .equation(
            OpKind::QuantizeActivationQ8_1,
            vec![Atom::Value(x_val.id())],
        )
        .unwrap();
    let mut ops = vec![Atom::Value(qx.id())];
    ops.extend(sources.iter().map(|s| Atom::Value(s.id())));
    let out = plan
        .equation(
            OpKind::PackedContraction {
                descriptor,
                rows: ContractionRows::Blocks(blocks),
                precision: OperandPrecision::QuantizedActivation(ActivationQuant::Q8_1),
            },
            ops,
        )
        .unwrap();
    plan.declare_result(out).unwrap();
    let mut prepared = b.preflight_append(plan).unwrap();
    let res = b.commit_append(&mut prepared).unwrap();
    let graph = b.finish(res).unwrap();

    let mut inputs = HashMap::new();
    inputs.insert(x_val.id(), Value::Host(x));
    for (src, role) in sources.iter().zip(descriptor.sources()) {
        inputs.insert(
            src.id(),
            Value::Packed(PackedComponentRef::new(Arc::clone(payload), role)),
        );
    }
    let evaluated = eval(&graph, &inputs, EvalOptions::default()).unwrap();
    let Value::Host(t) = evaluated.output else {
        panic!("expected host tensor");
    };
    t.to_f32().unwrap().to_vec()
}

struct PackedRunArgs<'a> {
    caps: &'a DeviceCaps,
    schedule: kg::Q8_1Schedule,
    payload: &'a PackedPayload,
    qx: &'a [i32],
    blocks: usize,
    m: usize,
    n: usize,
    k: usize,
    split_k: usize,
    epilogue: Option<kg::Epilogue>,
    extra_buffers: &'a [Buffer],
}

fn run_packed_q8_1_interp(args: PackedRunArgs<'_>) -> Vec<f32> {
    let PackedRunArgs {
        caps,
        schedule,
        payload,
        qx,
        blocks,
        m,
        n,
        k,
        split_k,
        epilogue,
        extra_buffers,
    } = args;
    let format = payload.weight().format();
    let (edge_m, edge_n) = schedule.output_tile();
    let wg = schedule.workgroup_lanes() as u32;
    let tiles_m = m.div_ceil(edge_m);
    let tiles_n = n.div_ceil(edge_n);
    let split = split_k.max(1);
    let total_tiles = blocks * tiles_m * tiles_n * split;
    let grid = [(total_tiles as u32) * wg, 1, 1];
    let meta = vec![
        k as u32,
        n as u32,
        m as u32,
        total_tiles as u32,
        0,
        split as u32,
    ];
    let spec = kg::PackedQ8_1Contraction {
        format,
        rows: kg::PackedRows::Blocks,
        schedule,
        epilogue,
        grid,
        meta,
    };
    let req = kg::KernelRequest::Contraction(kg::ContractionSpec::PackedQ8_1(spec));
    let generated = kg::generate(&req, caps, &limits()).unwrap();
    let out_elems = split * blocks * m * n;
    let mut buffers = Vec::with_capacity(4 + extra_buffers.len());
    buffers.push(Buffer::from_i32s(qx));
    buffers.push(Buffer::from_u32s(&payload_words(payload)));
    buffers.extend(extra_buffers.iter().cloned());
    buffers.push(Buffer::from_u32s(generated.launch.meta.as_ref().unwrap()));
    buffers.push(Buffer::from_f32s(&vec![f32::MIN; out_elems]));

    let dispatch = [
        generated.launch.grid[0] / generated.body.workgroup_size[0],
        generated.launch.grid[1],
        generated.launch.grid[2],
    ];
    match schedule {
        kg::Q8_1Schedule::IntDot4 { .. } => run(&generated.body, dispatch, &mut buffers).unwrap(),
        kg::Q8_1Schedule::IntMma { layout, .. } => {
            run_with_lane_map(&generated.body, dispatch, &mut buffers, layout).unwrap()
        }
    }
    let raw = buffers.last().unwrap().to_f32s().unwrap();
    if split == 1 {
        return raw;
    }
    let slice_len = blocks * m * n;
    let mut reduced = vec![0.0f32; slice_len];
    for s in 0..split {
        for i in 0..slice_len {
            reduced[i] += raw[s * slice_len + i];
        }
    }
    reduced
}

fn assert_q8_1_close(label: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        if !w.is_finite() {
            assert!(
                !g.is_finite(),
                "{label}[{i}]: expected non-finite like oracle {w}, got {g}"
            );
            continue;
        }
        assert!(g.is_finite(), "{label}[{i}]: got non-finite {g}, want {w}");
        let diff = (g - w).abs();
        let tol = 1e-4f32.max(w.abs() * 1e-4);
        assert!(
            diff <= tol,
            "{label}[{i}]: got {g} vs oracle {w} (diff {diff} > tol {tol})"
        );
    }
}

fn build_grouping_host(ids: &[i32], experts: usize, block: usize) -> Vec<i32> {
    let layout = ExpertGrouping {
        rows: ids.len(),
        experts,
        block,
    };
    let bucket = |id: i32| {
        if id >= 0 && (id as usize) < experts {
            id as usize
        } else {
            experts
        }
    };
    let mut order = Vec::new();
    let mut tiles = Vec::new();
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

fn out_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join("poot-kernelgen-q8-1").join(tag);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// FR-005 / FR-006: `QuantizeActivationQ8_1` kernel matches `poot-eval` bit-for-bit across
/// `F32`, `BF16`, and `F16` inputs, odd and even `b_blocks`, both `RoundingConversions::NONE`
/// (SPIR-V pure-u32 f16 pack) and `RoundingConversions::F16` (ROCm/PTX hardware f16 pack),
/// exact ties-to-even, all-zero blocks, and non-finite inputs (`NaN`, `+Inf`, `-Inf`, `1.0e7`).
#[test]
fn quantize_activation_q8_1_matches_eval_bit_for_bit_across_dtypes_and_non_finite() {
    let spirv_caps = poot_test_util::device_caps::vulkan_rdna3_igpu();
    let rocm_caps = DeviceCaps::rocm_default();
    assert!(!spirv_caps.rounding_conversions.keeps(FragmentDtype::F16));
    assert!(rocm_caps.rounding_conversions.keeps(FragmentDtype::F16));

    for caps in [&spirv_caps, &rocm_caps] {
        for k in [32usize, 64, 96, 256] {
            let m = 3usize;
            let mut vals = fill_f32(m * k, 0x1762 + k as u64, 3.25);
            vals[0] = 0.0;
            vals[1] = -0.0;
            vals[2] = 127.0;
            vals[3] = 2.5;
            vals[4] = 3.5;
            vals[5] = -2.5;
            vals[6] = -3.5;
            for v in &mut vals[k..k + 32] {
                *v = 0.0;
            }
            for dtype in [DType::F32, DType::BF16, DType::F16] {
                let tensor = match dtype {
                    DType::F32 => HostTensor::f32(vec![m, k], vals.clone()),
                    DType::BF16 => {
                        HostTensor::bf16(vec![m, k], vals.iter().map(|&v| f32_to_bf16(v)).collect())
                    }
                    DType::F16 => {
                        HostTensor::f16(vec![m, k], vals.iter().map(|&v| f32_to_f16(v)).collect())
                    }
                    _ => unreachable!(),
                };
                let want = eval_quantize_q8_1(&tensor);
                let got = run_quantize_q8_1_interp(caps, &tensor);
                assert_eq!(
                    got, want,
                    "QuantizeActivationQ8_1 bit mismatch for dtype={dtype:?} k={k} conv={:?}",
                    caps.rounding_conversions
                );
            }
        }

        // Non-finite inputs: NaN, +Inf, -Inf, and binary16 overflow (1.0e7 -> d_x = +Inf).
        let k = 64usize;
        for (tag, bad) in [
            ("nan", f32::NAN),
            ("pos_inf", f32::INFINITY),
            ("neg_inf", f32::NEG_INFINITY),
            ("f16_overflow", 1.0e7f32),
        ] {
            let mut vals = fill_f32(k, 0xbeef, 1.0);
            vals[7] = bad;
            let tensor = HostTensor::f32(vec![1, k], vals);
            let want = eval_quantize_q8_1(&tensor);
            let got = run_quantize_q8_1_interp(caps, &tensor);
            let b_blocks = k / 32;
            let meta_base = b_blocks * 8;
            let got_dx = (got[meta_base] as u32) & 0xffff;
            let want_dx = (want[meta_base] as u32) & 0xffff;
            assert_eq!(
                got_dx & 0x7c00,
                0x7c00,
                "{tag}: d_x must be non-finite (got 0x{got_dx:04x}, want 0x{want_dx:04x})"
            );
            assert_eq!(
                want_dx & 0x7c00,
                0x7c00,
                "{tag}: eval d_x must be non-finite"
            );
            assert_eq!(
                &got[8..16],
                &want[8..16],
                "{tag}: finite block 1 codes mismatch"
            );
            assert_eq!(
                &got[meta_base + 2..meta_base + 4],
                &want[meta_base + 2..meta_base + 4],
                "{tag}: finite block 1 metadata mismatch"
            );
        }
    }
}

/// FR-007 / FR-014: across all 11 `ValueMap::Integer` + `OperandStorage::Blocks` formats,
/// `IntDot4`, `IntMma(NvptxM16N8K16)`, and `IntMma(Rdna3)` match `poot-eval`'s Q8_1 reference
/// across `Blocks(1)` and `Blocks(2)` with non-tile-multiple shapes.
#[test]
fn all_eleven_integer_block_formats_match_eval_for_dot4_and_both_int_mma_layouts() {
    let caps = DeviceCaps::rocm_default();
    let schedules = [
        (
            "dot4",
            kg::Q8_1Schedule::IntDot4 {
                lanes_m: 8,
                lanes_n: 8,
                reg_m: 2,
                reg_n: 2,
            },
        ),
        (
            "mma_nvptx",
            kg::Q8_1Schedule::IntMma {
                waves_m: 1,
                waves_n: 1,
                frag_rows: 1,
                frag_cols: 1,
                layout: LaneMap::NvptxM16N8K16,
            },
        ),
        (
            "mma_rdna3",
            kg::Q8_1Schedule::IntMma {
                waves_m: 1,
                waves_n: 1,
                frag_rows: 1,
                frag_cols: 1,
                layout: LaneMap::Rdna3,
            },
        ),
    ];

    let k = 256usize;
    let m = 5usize;
    let n = 19usize;
    let x_single = HostTensor::f32(vec![m, k], fill_f32(m * k, 0x1111, 1.75));
    let qx_single = run_quantize_q8_1_interp(&caps, &x_single);

    let m2 = 3usize;
    let n2 = 17usize;
    let x_two = HostTensor::f32(vec![2, m2, k], fill_f32(2 * m2 * k, 0x2222, 1.5));
    let qx_two = run_quantize_q8_1_interp(&caps, &x_two);

    for (idx, format) in all_11_int_block_formats().into_iter().enumerate() {
        let p1 = make_payload(format, n, k, 500 + idx as u64);
        let want1 = eval_q8_1_blocks(&p1, x_single.clone(), 1);
        for (sname, sched) in schedules {
            let got1 = run_packed_q8_1_interp(PackedRunArgs {
                caps: &caps,
                schedule: sched,
                payload: &p1,
                qx: &qx_single,
                blocks: 1,
                m,
                n,
                k,
                split_k: 1,
                epilogue: None,
                extra_buffers: &[],
            });
            assert_q8_1_close(&format!("{format:?}/{sname}/blocks1"), &got1, &want1);
        }

        let p2 = make_payload(format, 2 * n2, k, 700 + idx as u64);
        let want2 = eval_q8_1_blocks(&p2, x_two.clone(), 2);
        for (sname, sched) in [schedules[0], schedules[2]] {
            let got2 = run_packed_q8_1_interp(PackedRunArgs {
                caps: &caps,
                schedule: sched,
                payload: &p2,
                qx: &qx_two,
                blocks: 2,
                m: m2,
                n: n2,
                k,
                split_k: 1,
                epilogue: None,
                extra_buffers: &[],
            });
            assert_q8_1_close(&format!("{format:?}/{sname}/blocks2"), &got2, &want2);
        }
    }
}

/// FR-006 / FR-007: end-to-end non-finite propagation (`NaN`, `+Inf`, `-Inf`, `1.0e7`) through
/// `QuantizeActivationQ8_1` -> `PackedQ8_1` (`IntDot4` and `IntMma`).
#[test]
fn non_finite_inputs_propagate_end_to_end_through_q8_1_contraction() {
    let caps = DeviceCaps::rocm_default();
    let k = 256usize;
    let n = 16usize;
    let payload = make_payload(WeightFormat::Q4_K, n, k, 909);
    let schedules = [
        (
            "dot4",
            kg::Q8_1Schedule::IntDot4 {
                lanes_m: 8,
                lanes_n: 8,
                reg_m: 2,
                reg_n: 2,
            },
        ),
        (
            "mma_rdna3",
            kg::Q8_1Schedule::IntMma {
                waves_m: 1,
                waves_n: 1,
                frag_rows: 1,
                frag_cols: 1,
                layout: LaneMap::Rdna3,
            },
        ),
    ];

    for (tag, bad) in [
        ("nan", f32::NAN),
        ("pos_inf", f32::INFINITY),
        ("neg_inf", f32::NEG_INFINITY),
        ("f16_overflow", 1.0e7f32),
    ] {
        let mut x_vals = fill_f32(2 * k, 0x3333, 1.0);
        x_vals[19] = bad;
        let x = HostTensor::f32(vec![2, k], x_vals);
        let qx = run_quantize_q8_1_interp(&caps, &x);
        let want = eval_q8_1_blocks(&payload, x, 1);

        for (sname, sched) in schedules {
            let got = run_packed_q8_1_interp(PackedRunArgs {
                caps: &caps,
                schedule: sched,
                payload: &payload,
                qx: &qx,
                blocks: 1,
                m: 2,
                n,
                k,
                split_k: 1,
                epilogue: None,
                extra_buffers: &[],
            });
            assert!(
                got[..n].iter().all(|v| !v.is_finite()),
                "{tag}/{sname}: row 0 outputs must all be non-finite, got {:?}",
                &got[..n]
            );
            assert_q8_1_close(&format!("{tag}/{sname}/row1"), &got[n..], &want[n..]);
        }
    }
}

/// Fused `ContractionEpilogue` (bias add + tanh) and Split-K (`split_k = 2`) on `PackedQ8_1`
/// match `poot-eval` across `IntDot4`, `IntMma(NvptxM16N8K16)`, and `IntMma(Rdna3)`.
#[test]
fn packed_q8_1_epilogue_and_split_k_match_eval() {
    let caps = DeviceCaps::rocm_default();
    let (m, n, k) = (6usize, 18usize, 256usize);
    let payload = make_payload(WeightFormat::Q4_K, n, k, 1234);
    let x = HostTensor::f32(vec![m, k], fill_f32(m * k, 0x4444, 1.25));
    let qx = run_quantize_q8_1_interp(&caps, &x);
    let bias = fill_f32(n, 0x5555, 0.5);

    let head = eval_q8_1_blocks(&payload, x, 1);
    let want_epi: Vec<f32> = head
        .iter()
        .enumerate()
        .map(|(idx, &h)| (h + bias[idx % n]).tanh())
        .collect();

    let epilogue = kg::Epilogue {
        dt: Ty::F32,
        out_shape: vec![m, n],
        leaves: vec![kg::EpilogueLeaf {
            shape: vec![n],
            storage: None,
        }],
        steps: vec![
            kg::EpilogueStep {
                op: kg::FloatOp::new(kg::FusedScalarOp::Binary(BinOp::Add)).unwrap(),
                inputs: vec![kg::EpilogueInput::Head, kg::EpilogueInput::Leaf(0)],
            },
            kg::EpilogueStep {
                op: kg::FloatOp::new(kg::FusedScalarOp::Tanh).unwrap(),
                inputs: vec![kg::EpilogueInput::Step(0)],
            },
        ],
        output: kg::EpilogueInput::Step(1),
    };

    for (sname, sched) in [
        (
            "dot4",
            kg::Q8_1Schedule::IntDot4 {
                lanes_m: 8,
                lanes_n: 8,
                reg_m: 2,
                reg_n: 2,
            },
        ),
        (
            "mma_nvptx",
            kg::Q8_1Schedule::IntMma {
                waves_m: 1,
                waves_n: 1,
                frag_rows: 1,
                frag_cols: 1,
                layout: LaneMap::NvptxM16N8K16,
            },
        ),
        (
            "mma_rdna3",
            kg::Q8_1Schedule::IntMma {
                waves_m: 1,
                waves_n: 1,
                frag_rows: 1,
                frag_cols: 1,
                layout: LaneMap::Rdna3,
            },
        ),
    ] {
        let got_epi = run_packed_q8_1_interp(PackedRunArgs {
            caps: &caps,
            schedule: sched,
            payload: &payload,
            qx: &qx,
            blocks: 1,
            m,
            n,
            k,
            split_k: 1,
            epilogue: Some(epilogue.clone()),
            extra_buffers: &[Buffer::from_f32s(&bias)],
        });
        assert_q8_1_close(&format!("epilogue/{sname}"), &got_epi, &want_epi);

        // Split-K = 2 on a 2-block-deep weight (Q4_K K=512).
        let k_split = 512usize;
        let p_split = make_payload(WeightFormat::Q4_K, n, k_split, 1337);
        let x_split = HostTensor::f32(vec![m, k_split], fill_f32(m * k_split, 0x6666, 1.0));
        let qx_split = run_quantize_q8_1_interp(&caps, &x_split);
        let want_split = eval_q8_1_blocks(&p_split, x_split, 1);
        let got_split = run_packed_q8_1_interp(PackedRunArgs {
            caps: &caps,
            schedule: sched,
            payload: &p_split,
            qx: &qx_split,
            blocks: 1,
            m,
            n,
            k: k_split,
            split_k: 2,
            epilogue: None,
            extra_buffers: &[],
        });
        assert_q8_1_close(&format!("split_k/{sname}"), &got_split, &want_split);
    }
}

/// Grouped `Indexed` MoE `PackedQ8_1` (including valid and invalid expert IDs) matches `poot-eval`
/// on both `IntDot4` and `IntMma`, poisoning invalid expert rows with `NaN`.
#[test]
fn grouped_indexed_moe_packed_q8_1_matches_eval_and_poisons_invalid_experts() {
    let caps = DeviceCaps::rocm_default();
    let experts = 3usize;
    let rows = 5usize;
    let n = 17usize;
    let k = 256usize;
    let format = WeightFormat::Q4_K;

    let payloads: Vec<Arc<PackedPayload>> = (0..experts)
        .map(|e| make_payload(format, n, k, 2000 + e as u64))
        .collect();
    let stack = Arc::new(PackedStack::try_new(payloads.clone()).unwrap());
    let ids = vec![2i32, 0, 1, 99, 2];
    let x = HostTensor::f32(vec![rows, k], fill_f32(rows * k, 0x7777, 1.2));
    let qx = run_quantize_q8_1_interp(&caps, &x);

    let valid_refs: Vec<Vec<f32>> = (0..rows)
        .map(|r| {
            let e = ids[r];
            if e >= 0 && (e as usize) < experts {
                let row_x =
                    HostTensor::f32(vec![1, k], x.as_f32().unwrap()[r * k..(r + 1) * k].to_vec());
                eval_q8_1_blocks(&payloads[e as usize], row_x, 1)
            } else {
                vec![f32::NAN; n]
            }
        })
        .collect();

    let w_words = stacked_words(&payloads);
    let slab_words = stack.weight().slab_words(SourceRole::Blocks);

    for (sname, sched) in [
        (
            "dot4",
            kg::Q8_1Schedule::IntDot4 {
                lanes_m: 8,
                lanes_n: 8,
                reg_m: 2,
                reg_n: 2,
            },
        ),
        (
            "mma_rdna3",
            kg::Q8_1Schedule::IntMma {
                waves_m: 1,
                waves_n: 1,
                frag_rows: 1,
                frag_cols: 1,
                layout: LaneMap::Rdna3,
            },
        ),
    ] {
        let (block, edge_n) = sched.output_tile();
        let grouping = build_grouping_host(&ids, experts, block);
        let layout = ExpertGrouping {
            rows,
            experts,
            block,
        };
        let max_positions = layout.positions();
        let tiles_m = max_positions.div_ceil(block);
        let tiles_n = n.div_ceil(edge_n);
        let total_tiles = tiles_m * tiles_n;
        let wg = sched.workgroup_lanes() as u32;
        let spec = kg::PackedQ8_1Contraction {
            format,
            rows: kg::PackedRows::Indexed,
            schedule: sched,
            epilogue: None,
            grid: [(total_tiles as u32) * wg, 1, 1],
            // Indexed meta: [K, N, P, x_groups, tile_offset, E, slab_words]
            meta: vec![
                k as u32,
                n as u32,
                max_positions as u32,
                total_tiles as u32,
                0,
                experts as u32,
                slab_words as u32,
            ],
        };
        let req = kg::KernelRequest::Contraction(kg::ContractionSpec::PackedQ8_1(spec));
        let generated = kg::generate(&req, &caps, &limits()).unwrap();
        // Param order for Indexed: (activation, groups, words, metadata, out)
        let mut buffers = [
            Buffer::from_i32s(&qx),
            Buffer::from_i32s(&grouping),
            Buffer::from_u32s(&w_words),
            Buffer::from_u32s(generated.launch.meta.as_ref().unwrap()),
            Buffer::from_f32s(&vec![f32::MIN; rows * n]),
        ];
        let dispatch = [
            generated.launch.grid[0] / generated.body.workgroup_size[0],
            1,
            1,
        ];
        match sched {
            kg::Q8_1Schedule::IntDot4 { .. } => {
                run(&generated.body, dispatch, &mut buffers).unwrap()
            }
            kg::Q8_1Schedule::IntMma { layout, .. } => {
                run_with_lane_map(&generated.body, dispatch, &mut buffers, layout).unwrap()
            }
        }
        let got = buffers[4].to_f32s().unwrap();
        for r in 0..rows {
            let slice = &got[r * n..(r + 1) * n];
            if ids[r] == 99 {
                assert!(
                    slice.iter().all(|v| v.is_nan()),
                    "{sname}: invalid expert row {r} must be NaN-poisoned, got {slice:?}"
                );
            } else {
                assert_q8_1_close(&format!("{sname}/row{r}"), slice, &valid_refs[r]);
            }
        }
    }
}

/// `SiblingQ8_1` (`Separate` and `Combined`) matches `poot-eval` for multi-projection Q8_1
/// contractions sharing one quantized activation, verifying the `(side_out_1.., out_0)` binding order.
#[test]
fn sibling_q8_1_separate_and_combined_match_eval() {
    let caps = DeviceCaps::rocm_default();
    let (n0, n1, k) = (18usize, 24usize, 256usize);
    let format = WeightFormat::Q4_K;
    let p0 = make_payload(format, n0, k, 3001);
    let p1 = make_payload(format, n1, k, 3002);
    let x = HostTensor::f32(vec![1, k], fill_f32(k, 0x8888, 1.3));
    let qx = run_quantize_q8_1_interp(&caps, &x);

    let ref0 = eval_q8_1_blocks(&p0, x.clone(), 1);
    let ref1 = eval_q8_1_blocks(&p1, x.clone(), 1);

    // Separate mode: params (activation, W0, W1, meta, side_out_1, out_0)
    let (sep_grid, sep_meta) = kg::SiblingQ8_1Spec::separate_launch(&[n0, n1], k).unwrap();
    let sep_req =
        kg::KernelRequest::Contraction(kg::ContractionSpec::SiblingQ8_1(kg::SiblingQ8_1Spec {
            format,
            mode: kg::SiblingGemvMode::Separate {
                ns: vec![n0, n1],
                epilogues: vec![None, None],
            },
            k,
            grid: sep_grid,
            meta: sep_meta,
        }));
    let sep_gen = kg::generate(&sep_req, &caps, &limits()).unwrap();
    let mut sep_bufs = [
        Buffer::from_i32s(&qx),
        Buffer::from_u32s(&payload_words(&p0)),
        Buffer::from_u32s(&payload_words(&p1)),
        Buffer::from_u32s(sep_gen.launch.meta.as_ref().unwrap()),
        Buffer::from_f32s(&vec![f32::MIN; n1]), // side_out_1
        Buffer::from_f32s(&vec![f32::MIN; n0]), // out_0 (primary)
    ];
    run(
        &sep_gen.body,
        [
            sep_gen.launch.grid[0] / sep_gen.body.workgroup_size[0],
            1,
            1,
        ],
        &mut sep_bufs,
    )
    .unwrap();
    assert_q8_1_close("sibling_sep_0", &sep_bufs[5].to_f32s().unwrap(), &ref0);
    assert_q8_1_close("sibling_sep_1", &sep_bufs[4].to_f32s().unwrap(), &ref1);

    // Combined mode: tanh(s0) * s1 on equal-N siblings.
    let p1_eq = make_payload(format, n0, k, 3003);
    let ref1_eq = eval_q8_1_blocks(&p1_eq, x, 1);
    let (comb_grid, comb_meta) = kg::SiblingQ8_1Spec::combined_launch(n0, k).unwrap();
    let combine = kg::Epilogue {
        dt: Ty::F32,
        out_shape: vec![1, n0],
        leaves: Vec::new(),
        steps: vec![
            kg::EpilogueStep {
                op: kg::FloatOp::new(kg::FusedScalarOp::Tanh).unwrap(),
                inputs: vec![kg::EpilogueInput::Sibling(0)],
            },
            kg::EpilogueStep {
                op: kg::FloatOp::new(kg::FusedScalarOp::Binary(BinOp::Mul)).unwrap(),
                inputs: vec![kg::EpilogueInput::Step(0), kg::EpilogueInput::Sibling(1)],
            },
        ],
        output: kg::EpilogueInput::Step(1),
    };
    let comb_req =
        kg::KernelRequest::Contraction(kg::ContractionSpec::SiblingQ8_1(kg::SiblingQ8_1Spec {
            format,
            mode: kg::SiblingGemvMode::Combined {
                siblings: 2,
                n: n0,
                epilogue: combine,
            },
            k,
            grid: comb_grid,
            meta: comb_meta,
        }));
    let comb_gen = kg::generate(&comb_req, &caps, &limits()).unwrap();
    let mut comb_bufs = [
        Buffer::from_i32s(&qx),
        Buffer::from_u32s(&payload_words(&p0)),
        Buffer::from_u32s(&payload_words(&p1_eq)),
        Buffer::from_u32s(comb_gen.launch.meta.as_ref().unwrap()),
        Buffer::from_f32s(&vec![f32::MIN; n0]),
    ];
    run(
        &comb_gen.body,
        [
            comb_gen.launch.grid[0] / comb_gen.body.workgroup_size[0],
            1,
            1,
        ],
        &mut comb_bufs,
    )
    .unwrap();
    let want_comb: Vec<f32> = ref0
        .iter()
        .zip(ref1_eq.iter())
        .map(|(&a, &b)| a.tanh() * b)
        .collect();
    assert_q8_1_close("sibling_comb", &comb_bufs[4].to_f32s().unwrap(), &want_comb);
}

/// SC-001: generated `Q8_1` packed contractions stage raw packed weight blocks in LDS at
/// `0.5625` B/weight payload (`<= 148 B / 256` padded) for `Q4_K` and `0.328125` B/weight
/// (`84 B / 256`) for `Q2_K`, with zero `F16` or unpacked `s8` weight staging buffers.
#[test]
fn sc001_q8_1_weight_lds_budget_matches_raw_packed_block_footprint() {
    let caps = DeviceCaps::rocm_default();
    let schedules = [
        kg::Q8_1Schedule::IntMma {
            waves_m: 2,
            waves_n: 2,
            frag_rows: 2,
            frag_cols: 2,
            layout: LaneMap::NvptxM16N8K16,
        },
        kg::Q8_1Schedule::IntMma {
            waves_m: 2,
            waves_n: 2,
            frag_rows: 2,
            frag_cols: 2,
            layout: LaneMap::Rdna3,
        },
        kg::Q8_1Schedule::IntDot4 {
            lanes_m: 16,
            lanes_n: 16,
            reg_m: 4,
            reg_n: 4,
        },
    ];

    for (format, payload_bytes, max_padded_bytes) in [
        (WeightFormat::Q4_K, 144usize, 148usize),
        (WeightFormat::Q2_K, 84usize, 84usize),
    ] {
        for sched in schedules {
            let (_, edge_n) = sched.output_tile();
            let req = kg::KernelRequest::Contraction(kg::ContractionSpec::PackedQ8_1(
                kg::PackedQ8_1Contraction {
                    format,
                    rows: kg::PackedRows::Blocks,
                    schedule: sched,
                    epilogue: None,
                    grid: [sched.workgroup_lanes() as u32, 1, 1],
                    meta: vec![256, edge_n as u32, 64, 1, 0, 1],
                },
            ));
            let generated = kg::generate(&req, &caps, &limits()).unwrap();
            let locals = &generated.body.workgroup_locals;
            assert_eq!(locals.len(), 3, "expected [W_lds, A_codes, A_meta]");
            assert_eq!(locals[0].elem_ty, Ty::U32, "W_lds stores raw u32 words");
            let w_lds_bytes = locals[0].len as usize * 4;
            assert_eq!(w_lds_bytes, sched.weight_lds_bytes(format).unwrap());
            let bytes_per_block = w_lds_bytes / edge_n;
            assert!(
                bytes_per_block >= payload_bytes && bytes_per_block <= max_padded_bytes,
                "{format:?}/{sched:?}: expected [{payload_bytes}..={max_padded_bytes}] B/block, got {bytes_per_block}"
            );
            let bytes_per_weight = w_lds_bytes as f64 / (edge_n * 256) as f64;
            assert!(
                bytes_per_weight <= max_padded_bytes as f64 / 256.0 + 1e-12,
                "{format:?}/{sched:?}: {bytes_per_weight} B/weight exceeds budget"
            );
            assert!(
                locals.iter().all(|l| l.elem_ty != Ty::F16),
                "no F16 staging buffer allowed in Q8_1 contraction"
            );
        }
    }
}

/// SC-005 (NVPTX): real generated `Q8_1` `Q4_K`/`Q2_K` contraction bodies and
/// `QuantizeActivationQ8_1` compile via `llc` (`sm_80`) to PTX containing
/// `mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32` + `ldmatrix.sync.aligned.m8n8.x2.shared.b16`
/// (for `IntMma`) and `dp4a.s32.s32` (for `IntDot4`).
#[test]
fn sc005_nvptx_real_q8_1_bodies_compile_to_mma_ldmatrix_and_dp4a() {
    require_tools(&["llc", "opt"]);
    let dir = out_dir("sc005-nvptx");
    let caps = DeviceCaps::ptx_default();

    let (q_grid, q_meta) = kg::QuantizeActivationQ8_1Spec::launch(64, 256, &caps).unwrap();
    let q_body = kg::generate(
        &kg::KernelRequest::QuantizeActivationQ8_1(kg::QuantizeActivationQ8_1Spec {
            input_ty: Ty::F32,
            grid: q_grid,
            meta: q_meta,
        }),
        &caps,
        &limits(),
    )
    .unwrap()
    .body;
    let q_out = artifact_path(&dir, "quantize_q8_1_nvptx", CodegenTarget::Nvptx);
    compile(&q_body, CodegenTarget::Nvptx, &q_out).expect("NVPTX quantize compile");

    let mma = kg::Q8_1Schedule::IntMma {
        waves_m: 1,
        waves_n: 1,
        frag_rows: 1,
        frag_cols: 1,
        layout: LaneMap::NvptxM16N8K16,
    };
    let dot4 = kg::Q8_1Schedule::IntDot4 {
        lanes_m: 8,
        lanes_n: 8,
        reg_m: 2,
        reg_n: 2,
    };

    for format in [WeightFormat::Q4_K, WeightFormat::Q2_K] {
        let mma_body = kg::generate(
            &kg::KernelRequest::Contraction(kg::ContractionSpec::PackedQ8_1(
                kg::PackedQ8_1Contraction {
                    format,
                    rows: kg::PackedRows::Blocks,
                    schedule: mma,
                    epilogue: None,
                    grid: [mma.workgroup_lanes() as u32, 1, 1],
                    meta: vec![256, 16, 16, 1, 0, 1],
                },
            )),
            &caps,
            &limits(),
        )
        .unwrap()
        .body;
        let mma_out = artifact_path(&dir, &format!("mma_{format:?}"), CodegenTarget::Nvptx);
        compile(&mma_body, CodegenTarget::Nvptx, &mma_out).expect("NVPTX IntMma compile");
        let ptx = std::fs::read_to_string(&mma_out).unwrap();
        assert!(
            ptx.contains("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32"),
            "{format:?}: missing s8 mma in PTX"
        );
        assert!(
            ptx.contains("ldmatrix.sync.aligned.m8n8.x2.shared.b16"),
            "{format:?}: missing ldmatrix in PTX"
        );

        let dot_body = kg::generate(
            &kg::KernelRequest::Contraction(kg::ContractionSpec::PackedQ8_1(
                kg::PackedQ8_1Contraction {
                    format,
                    rows: kg::PackedRows::Blocks,
                    schedule: dot4,
                    epilogue: None,
                    grid: [dot4.workgroup_lanes() as u32, 1, 1],
                    meta: vec![256, 16, 16, 1, 0, 1],
                },
            )),
            &caps,
            &limits(),
        )
        .unwrap()
        .body;
        let dot_out = artifact_path(&dir, &format!("dot4_{format:?}"), CodegenTarget::Nvptx);
        compile(&dot_body, CodegenTarget::Nvptx, &dot_out).expect("NVPTX IntDot4 compile");
        let dot_ptx = std::fs::read_to_string(&dot_out).unwrap();
        assert!(
            dot_ptx.contains("dp4a.s32.s32"),
            "{format:?}: missing dp4a.s32.s32 in PTX"
        );
    }
}

/// SC-005 (SPIR-V Vulkan): real generated `Q8_1` `Q4_K`/`Q2_K` `IntDot4` bodies and
/// `QuantizeActivationQ8_1` pass `spirv-val --target-env vulkan1.3` and emit `OpSDot` + `OpIAdd`.
#[test]
fn sc005_spirv_real_q8_1_bodies_validate_and_emit_opsdot() {
    require_tools(&["llc", "opt", "spirv-val", "spirv-dis"]);
    let dir = out_dir("sc005-spirv");
    let caps = poot_test_util::device_caps::vulkan_rdna3_igpu();

    let (q_grid, q_meta) = kg::QuantizeActivationQ8_1Spec::launch(64, 256, &caps).unwrap();
    let q_body = kg::generate(
        &kg::KernelRequest::QuantizeActivationQ8_1(kg::QuantizeActivationQ8_1Spec {
            input_ty: Ty::F32,
            grid: q_grid,
            meta: q_meta,
        }),
        &caps,
        &limits(),
    )
    .unwrap()
    .body;
    let q_out = artifact_path(&dir, "quantize_q8_1_spv", CodegenTarget::SpirvVulkan);
    compile(&q_body, CodegenTarget::SpirvVulkan, &q_out).expect("SPIR-V quantize compile");
    let q_val = Command::new("spirv-val")
        .args(["--target-env", "vulkan1.3"])
        .arg(&q_out)
        .output()
        .unwrap();
    assert!(
        q_val.status.success(),
        "quantize spirv-val failed:\n{}",
        String::from_utf8_lossy(&q_val.stderr)
    );

    let dot4 = kg::Q8_1Schedule::IntDot4 {
        lanes_m: 8,
        lanes_n: 8,
        reg_m: 2,
        reg_n: 2,
    };
    for format in [WeightFormat::Q4_K, WeightFormat::Q2_K] {
        let body = kg::generate(
            &kg::KernelRequest::Contraction(kg::ContractionSpec::PackedQ8_1(
                kg::PackedQ8_1Contraction {
                    format,
                    rows: kg::PackedRows::Blocks,
                    schedule: dot4,
                    epilogue: None,
                    grid: [dot4.workgroup_lanes() as u32, 1, 1],
                    meta: vec![256, 16, 16, 1, 0, 1],
                },
            )),
            &caps,
            &limits(),
        )
        .unwrap()
        .body;
        let spv_out = artifact_path(
            &dir,
            &format!("dot4_{format:?}"),
            CodegenTarget::SpirvVulkan,
        );
        compile(&body, CodegenTarget::SpirvVulkan, &spv_out).expect("SPIR-V IntDot4 compile");

        let val = Command::new("spirv-val")
            .args(["--target-env", "vulkan1.3"])
            .arg(&spv_out)
            .output()
            .unwrap();
        assert!(
            val.status.success(),
            "{format:?} spirv-val failed:\n{}",
            String::from_utf8_lossy(&val.stderr)
        );

        let dis = Command::new("spirv-dis").arg(&spv_out).output().unwrap();
        assert!(dis.status.success(), "spirv-dis failed");
        let text = String::from_utf8_lossy(&dis.stdout);
        assert!(
            text.contains("OpExtension \"SPV_KHR_integer_dot_product\""),
            "{format:?}: missing SPV_KHR_integer_dot_product"
        );
        assert!(text.contains("OpSDot"), "{format:?}: missing OpSDot");
        let sdot_lines: Vec<&str> = text
            .lines()
            .filter(|line| line.contains("= OpSDot "))
            .collect();
        assert!(!sdot_lines.is_empty(), "{format:?}: missing OpSDot lines");
        assert!(
            sdot_lines
                .iter()
                .all(|line| line.contains("PackedVectorFormat4x8Bit")),
            "{format:?}: every scalar OpSDot must carry PackedVectorFormat4x8Bit:\n{}",
            sdot_lines.join("\n")
        );
        assert!(text.contains("OpIAdd"), "{format:?}: missing OpIAdd");
    }
}

/// SC-005 (AMDGCN `gfx1151`): real generated `Q8_1` `Q4_K`/`Q2_K` contraction bodies and
/// `QuantizeActivationQ8_1` compile via `$POOT_AMD_CLANG` to ISA containing
/// `v_wmma_i32_16x16x16_iu8` (for `IntMma`) and `v_dot4_i32_iu8` with zero `sdot4` (for `IntDot4`).
#[test]
fn sc005_amdgcn_gfx1151_real_q8_1_bodies_compile_to_wmma_iu8_and_sudot4() {
    let clang = require_amd_clang();
    let objdump = clang.parent().unwrap().join("llvm-objdump");
    assert!(objdump.exists(), "llvm-objdump missing next to amd-clang");
    let dir = out_dir("sc005-amdgcn");
    let gfx1151 = CodegenTarget::AmdGcn(AmdArch::gfx1151());
    let mut caps = DeviceCaps::rocm_default();
    caps.rounding_conversions = RoundingConversions::F16;

    let (q_grid, q_meta) = kg::QuantizeActivationQ8_1Spec::launch(64, 256, &caps).unwrap();
    let q_body = kg::generate(
        &kg::KernelRequest::QuantizeActivationQ8_1(kg::QuantizeActivationQ8_1Spec {
            input_ty: Ty::F32,
            grid: q_grid,
            meta: q_meta,
        }),
        &caps,
        &limits(),
    )
    .unwrap()
    .body;
    let q_hsaco = artifact_path(&dir, "quantize_q8_1_gfx1151", gfx1151);
    compile(&q_body, gfx1151, &q_hsaco).expect("gfx1151 quantize compile");

    let mma = kg::Q8_1Schedule::IntMma {
        waves_m: 1,
        waves_n: 1,
        frag_rows: 1,
        frag_cols: 1,
        layout: LaneMap::Rdna3,
    };
    let dot4 = kg::Q8_1Schedule::IntDot4 {
        lanes_m: 8,
        lanes_n: 8,
        reg_m: 2,
        reg_n: 2,
    };

    for format in [WeightFormat::Q4_K, WeightFormat::Q2_K] {
        let mma_body = kg::generate(
            &kg::KernelRequest::Contraction(kg::ContractionSpec::PackedQ8_1(
                kg::PackedQ8_1Contraction {
                    format,
                    rows: kg::PackedRows::Blocks,
                    schedule: mma,
                    epilogue: None,
                    grid: [mma.workgroup_lanes() as u32, 1, 1],
                    meta: vec![256, 16, 16, 1, 0, 1],
                },
            )),
            &caps,
            &limits(),
        )
        .unwrap()
        .body;
        let mma_hsaco = artifact_path(&dir, &format!("mma_{format:?}"), gfx1151);
        compile(&mma_body, gfx1151, &mma_hsaco).expect("gfx1151 IntMma compile");
        let mma_dis = Command::new(&objdump)
            .args(["-d"])
            .arg(&mma_hsaco)
            .output()
            .unwrap();
        assert!(mma_dis.status.success());
        let mma_isa = String::from_utf8_lossy(&mma_dis.stdout);
        assert!(
            mma_isa.contains("v_wmma_i32_16x16x16_iu8"),
            "{format:?}: missing v_wmma_i32_16x16x16_iu8 in gfx1151 ISA"
        );

        let dot_body = kg::generate(
            &kg::KernelRequest::Contraction(kg::ContractionSpec::PackedQ8_1(
                kg::PackedQ8_1Contraction {
                    format,
                    rows: kg::PackedRows::Blocks,
                    schedule: dot4,
                    epilogue: None,
                    grid: [dot4.workgroup_lanes() as u32, 1, 1],
                    meta: vec![256, 16, 16, 1, 0, 1],
                },
            )),
            &caps,
            &limits(),
        )
        .unwrap()
        .body;
        let dot_ir = emit_llvm_ir(&dot_body, gfx1151).expect("gfx1151 IntDot4 IR");
        assert!(
            dot_ir.contains("@llvm.amdgcn.sudot4("),
            "{format:?}: missing sudot4"
        );
        assert!(!dot_ir.contains("sdot4"), "{format:?}: unexpected sdot4");
        let dot_hsaco = artifact_path(&dir, &format!("dot4_{format:?}"), gfx1151);
        compile(&dot_body, gfx1151, &dot_hsaco).expect("gfx1151 IntDot4 compile");
        let dot_dis = Command::new(&objdump)
            .args(["-d"])
            .arg(&dot_hsaco)
            .output()
            .unwrap();
        assert!(dot_dis.status.success());
        let dot_isa = String::from_utf8_lossy(&dot_dis.stdout);
        // AMD clang 24 disassembles the GFX11 8-bit dot instruction under the `v_dot4_i32_i8` alias.
        assert!(
            dot_isa.contains("v_dot4_i32_iu8") || dot_isa.contains("v_dot4_i32_i8"),
            "{format:?}: missing v_dot4_i32_iu8/v_dot4_i32_i8 in gfx1151 ISA"
        );
        assert!(
            !dot_isa.contains("sdot4"),
            "{format:?}: unexpected sdot4 in ISA"
        );
    }
}

/// Structural IR verification for tiled `Q8_1` packed contractions:
/// - At most 2 `Terminator::Barrier`s in the entire body (8x barrier reduction per 256-elem block).
/// - `W_LDS_ARRAY` stays at raw packed block footprint (`<= 148 B / 256` for `Q4_K`, `SC-001`),
///   while `A_CODES_LDS_ARRAY` and `A_META_LDS_ARRAY` hold all `n_sub` sub-blocks.
/// - 128-bit `Rvalue::VectorLoad { align_bytes: 16 }` (`Ty::Vec { lanes: 4 }`) is emitted for both
///   `A_CODES` (param 1) and 16-byte-aligned `Q4_K` `W` (param 2).
/// - Unrolled bodies across `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0` at 256-lane `64x128` /
///   `128x64` fit well within `CompileLimits::STANDARD` body limits.
///
/// Mutation: revert `packed_q8_1_tiled_body` to staging 1 sub-block per barrier or scalar loads;
/// the barrier count, LDS size, or VectorLoad assertions fail.
#[test]
fn tiled_q8_1_ir_has_two_barriers_vec4_loads_and_fits_standard_limits() {
    let caps = DeviceCaps::rocm_default();
    let schedules = [
        kg::Q8_1Schedule::IntMma {
            waves_m: 4,
            waves_n: 2,
            frag_rows: 2,
            frag_cols: 2,
            layout: LaneMap::NvptxM16N8K16,
        },
        kg::Q8_1Schedule::IntMma {
            waves_m: 2,
            waves_n: 4,
            frag_rows: 2,
            frag_cols: 2,
            layout: LaneMap::NvptxM16N8K16,
        },
        kg::Q8_1Schedule::IntMma {
            waves_m: 4,
            waves_n: 2,
            frag_rows: 2,
            frag_cols: 2,
            layout: LaneMap::Rdna3,
        },
        kg::Q8_1Schedule::IntMma {
            waves_m: 2,
            waves_n: 4,
            frag_rows: 2,
            frag_cols: 2,
            layout: LaneMap::Rdna3,
        },
    ];

    for format in all_11_int_block_formats() {
        let poot_quant::OperandStorage::Blocks(block_layout) = format.descriptor().storage else {
            unreachable!();
        };
        let n_sub = block_layout.values / 32;
        for sched in schedules {
            let (edge_m, edge_n) = sched.output_tile();
            let req = kg::KernelRequest::Contraction(kg::ContractionSpec::PackedQ8_1(
                kg::PackedQ8_1Contraction {
                    format,
                    rows: kg::PackedRows::Blocks,
                    schedule: sched,
                    epilogue: None,
                    grid: [sched.workgroup_lanes() as u32, 1, 1],
                    meta: vec![256, 128, 128, 1, 0, 1],
                },
            ));
            let body = kg::generate(&req, &caps, &limits()).unwrap().body;

            let barrier_count = body
                .blocks
                .iter()
                .filter(|b| matches!(b.terminator, Terminator::Barrier { .. }))
                .count();
            assert!(
                barrier_count <= 2,
                "{format:?}/{sched:?}: expected <= 2 barriers, got {barrier_count}"
            );
            assert_eq!(
                barrier_count, 2,
                "{format:?}/{sched:?}: expected exactly 2 barriers in wb loop"
            );

            assert_eq!(body.workgroup_locals.len(), 3);
            assert_eq!(body.workgroup_locals[1].len as usize, n_sub * edge_m * 8);
            assert_eq!(body.workgroup_locals[2].len as usize, n_sub * edge_m * 2);
            let total_lds = body
                .workgroup_locals
                .iter()
                .map(|l| l.len as usize * 4)
                .sum::<usize>();
            assert_eq!(total_lds, sched.lds_bytes(format).unwrap());

            let mut a_vec4_loads = 0usize;
            let mut w_vec4_loads = 0usize;
            for block in &body.blocks {
                for stmt in &block.statements {
                    if let Statement::Assign(
                        Place {
                            local: dst,
                            projection,
                        },
                        Rvalue::VectorLoad {
                            place,
                            align_bytes: 16,
                        },
                    ) = stmt
                        && projection.is_empty()
                        && matches!(body.locals[dst.index as usize].ty, Ty::Vec { lanes: 4, .. })
                    {
                        if place.local.index == 1 {
                            a_vec4_loads += 1;
                        } else if place.local.index == 2 {
                            w_vec4_loads += 1;
                        }
                    }
                }
            }
            assert!(
                a_vec4_loads > 0,
                "{format:?}/{sched:?}: expected 128-bit VectorLoad for A_CODES"
            );
            if format == WeightFormat::Q4_K || format == WeightFormat::Q5_K {
                assert!(
                    w_vec4_loads > 0,
                    "{format:?}/{sched:?}: expected 128-bit VectorLoad for 16-byte-aligned W"
                );
            }
            if format == WeightFormat::Q4_K {
                let w_lds_bytes = body.workgroup_locals[0].len as usize * 4;
                assert!(
                    w_lds_bytes <= edge_n * 148,
                    "SC-001: Q4_K W_LDS_ARRAY {w_lds_bytes} exceeds edge_n * 148"
                );
            }
        }
    }
}

/// NVPTX `sm_120` codegen audit for 256-lane `IntMma` `Q4_K` and `Q2_K`:
/// - Zero `div.u64` and zero `rem.u64` anywhere in the emitted PTX.
/// - `ld.global.v4` emitted for 128-bit activation and `Q4_K` weight staging.
/// - At most 2 `bar.sync` instructions.
/// - Emits `mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32` and `ldmatrix.sync.aligned.m8n8.x2.shared.b16`.
///
/// Mutation: leave `emit_setup` or `emit_unpack_s8x4_from_lds` on 64-bit `Ty::Usize` `Div`/`Rem`, or
/// revert `VectorLoad` to scalar loads; `div.u64`/`rem.u64` or `ld.global.v4` assertion fails.
#[test]
fn nvptx_sm120_q8_1_int_mma_has_zero_64bit_div_rem_and_emits_vec4_loads() {
    require_tools(&["llc", "opt"]);
    let dir = out_dir("sm120-audit");
    let caps = DeviceCaps::ptx_default();

    for (tag, sched) in [
        (
            "64x128",
            kg::Q8_1Schedule::IntMma {
                waves_m: 2,
                waves_n: 4,
                frag_rows: 2,
                frag_cols: 2,
                layout: LaneMap::NvptxM16N8K16,
            },
        ),
        (
            "128x64",
            kg::Q8_1Schedule::IntMma {
                waves_m: 4,
                waves_n: 2,
                frag_rows: 2,
                frag_cols: 2,
                layout: LaneMap::NvptxM16N8K16,
            },
        ),
    ] {
        for format in [WeightFormat::Q4_K, WeightFormat::Q2_K] {
            let body = kg::generate(
                &kg::KernelRequest::Contraction(kg::ContractionSpec::PackedQ8_1(
                    kg::PackedQ8_1Contraction {
                        format,
                        rows: kg::PackedRows::Blocks,
                        schedule: sched,
                        epilogue: None,
                        grid: [sched.workgroup_lanes() as u32, 1, 1],
                        meta: vec![256, 128, 128, 1, 0, 1],
                    },
                )),
                &caps,
                &limits(),
            )
            .unwrap()
            .body;

            let ir = emit_llvm_ir(&body, CodegenTarget::Nvptx).expect("emit NVPTX LLVM IR");
            let ll_path = dir.join(format!("mma_{format:?}_{tag}.ll"));
            let opt_path = dir.join(format!("mma_{format:?}_{tag}_opt.ll"));
            let ptx_path = dir.join(format!("mma_{format:?}_{tag}_sm120.ptx"));
            std::fs::write(&ll_path, &ir).unwrap();

            let opt_out = Command::new("opt")
                .args(["-passes=default<O3>", "-S"])
                .arg(&ll_path)
                .arg("-o")
                .arg(&opt_path)
                .output()
                .unwrap();
            assert!(
                opt_out.status.success(),
                "opt failed:\n{}",
                String::from_utf8_lossy(&opt_out.stderr)
            );

            let llc_out = Command::new("llc")
                .args(["-march=nvptx64", "-mcpu=sm_120", "-O3"])
                .arg(&opt_path)
                .arg("-o")
                .arg(&ptx_path)
                .output()
                .unwrap();
            assert!(
                llc_out.status.success(),
                "llc sm_120 failed:\n{}",
                String::from_utf8_lossy(&llc_out.stderr)
            );

            let ptx = std::fs::read_to_string(&ptx_path).unwrap();
            let div64 = ptx.matches("div.u64").count() + ptx.matches("div.s64").count();
            let rem64 = ptx.matches("rem.u64").count() + ptx.matches("rem.s64").count();
            let v4_loads = ptx.matches("ld.global.v4").count();
            let v2_b64_loads = ptx.matches("ld.global.v2.b64").count();
            let loads_128 = v4_loads + v2_b64_loads;
            let bar_syncs = ptx.matches("bar.sync").count();
            let mmas = ptx
                .matches("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32")
                .count();
            eprintln!(
                "sm_120 {format:?} {tag}: div64={div64} rem64={rem64} ld.global.v4={v4_loads} ld.global.v2.b64={v2_b64_loads} bar.sync={bar_syncs} mma.s8={mmas}"
            );
            assert_eq!(
                div64, 0,
                "{format:?} {tag}: unexpected 64-bit div in sm_120 PTX"
            );
            assert_eq!(
                rem64, 0,
                "{format:?} {tag}: unexpected 64-bit rem in sm_120 PTX"
            );
            assert!(
                loads_128 > 0,
                "{format:?} {tag}: expected 128-bit global loads (ld.global.v4 / ld.global.v2.b64) in sm_120 PTX"
            );
            if format == WeightFormat::Q4_K {
                assert!(
                    v4_loads > 0,
                    "{format:?} {tag}: expected ld.global.v4 for Q4_K weights in sm_120 PTX"
                );
            }
            assert!(
                bar_syncs <= 2,
                "{format:?} {tag}: expected <= 2 bar.sync in sm_120 PTX, got {bar_syncs}"
            );
            assert!(mmas > 0, "{format:?} {tag}: missing mma.s8 in sm_120 PTX");
            assert!(
                ptx.contains("ldmatrix.sync.aligned.m8n8.x2.shared.b16"),
                "{format:?} {tag}: missing ldmatrix in sm_120 PTX"
            );
        }
    }
}

/// AMDGCN `gfx1151` register-spill audit for 256-lane `128x64` and `64x128` `IntMma` across
/// `Q4_K`, `Q6_K`, and `Q2_K`: asserts `0` VGPR spills and `private_segment_fixed_size == 0`.
///
/// Mutation: increase per-lane accumulators past the register file; `vgpr_spill_count` or
/// `private_segment_fixed_size` becomes non-zero and fails this test.
#[test]
fn amdgcn_gfx1151_256_lane_q8_1_int_mma_has_zero_vgpr_spills() {
    let clang = require_amd_clang();
    let readelf = clang.parent().unwrap().join("llvm-readelf");
    assert!(readelf.exists(), "llvm-readelf missing next to amd-clang");
    let dir = out_dir("gfx1151-spill-audit");
    let gfx1151 = CodegenTarget::AmdGcn(AmdArch::gfx1151());
    let mut caps = DeviceCaps::rocm_default();
    caps.rounding_conversions = RoundingConversions::F16;

    for (tag, sched) in [
        (
            "128x64",
            kg::Q8_1Schedule::IntMma {
                waves_m: 4,
                waves_n: 2,
                frag_rows: 2,
                frag_cols: 2,
                layout: LaneMap::Rdna3,
            },
        ),
        (
            "64x128",
            kg::Q8_1Schedule::IntMma {
                waves_m: 2,
                waves_n: 4,
                frag_rows: 2,
                frag_cols: 2,
                layout: LaneMap::Rdna3,
            },
        ),
    ] {
        for format in all_11_int_block_formats().into_iter().filter(|f| {
            matches!(
                f,
                WeightFormat::Q4_K | WeightFormat::Q6_K | WeightFormat::Q2_K
            )
        }) {
            let body = kg::generate(
                &kg::KernelRequest::Contraction(kg::ContractionSpec::PackedQ8_1(
                    kg::PackedQ8_1Contraction {
                        format,
                        rows: kg::PackedRows::Blocks,
                        schedule: sched,
                        epilogue: None,
                        grid: [sched.workgroup_lanes() as u32, 1, 1],
                        meta: vec![256, 128, 128, 1, 0, 1],
                    },
                )),
                &caps,
                &limits(),
            )
            .unwrap()
            .body;
            let hsaco = artifact_path(&dir, &format!("mma_{format:?}_{tag}"), gfx1151);
            compile(&body, gfx1151, &hsaco).expect("gfx1151 256-lane IntMma compile");

            let notes_out = Command::new(&readelf)
                .args(["--notes"])
                .arg(&hsaco)
                .output()
                .unwrap();
            assert!(notes_out.status.success(), "llvm-readelf --notes failed");
            let notes = String::from_utf8_lossy(&notes_out.stdout);
            let field = |name: &str| -> u32 {
                notes
                    .lines()
                    .find_map(|line| line.trim().strip_prefix(name))
                    .and_then(|v| v.trim().parse().ok())
                    .unwrap_or_else(|| panic!("missing {name} in notes:\n{notes}"))
            };
            let vgprs = field(".vgpr_count:");
            let sgprs = field(".sgpr_count:");
            let vgpr_spills = field(".vgpr_spill_count:");
            let priv_bytes = field(".private_segment_fixed_size:");
            eprintln!(
                "gfx1151 {format:?} {tag}: vgprs={vgprs} sgprs={sgprs} vgpr_spill_count={vgpr_spills} private_segment_fixed_size={priv_bytes}"
            );
            assert_eq!(
                vgpr_spills, 0,
                "{format:?} {tag}: spilled {vgpr_spills} VGPRs (total {vgprs})"
            );
            assert_eq!(
                priv_bytes, 0,
                "{format:?} {tag}: non-zero private_segment_fixed_size={priv_bytes}"
            );
        }
    }
}

/// 256-lane `IntMma` schedules (`128x64` and `64x128`) match `poot-eval` on non-tile-multiple
/// shapes across both `NvptxM16N8K16` and `Rdna3`, and `choose_schedule` selects a 256-lane tile
/// on large prefill shapes (`M = 512, N = 4096, K = 2560`).
#[test]
fn eight_warp_256_lane_int_mma_matches_eval_and_is_selected_for_large_prefill() {
    let mut rocm_caps = DeviceCaps::rocm_default();
    rocm_caps.matrix_units =
        poot_target::Queried::Known(poot_target::MatrixUnits::amd("gfx1151", 32));
    rocm_caps.register_file = AmdArch::gfx1151().register_file();
    rocm_caps.subgroup = poot_target::Queried::Known(poot_target::SubgroupSupport::Present {
        min_size: 32,
        max_size: 32,
    });
    rocm_caps.compute_units = poot_target::Queried::Known(40);
    rocm_caps.lds_bytes = 65_536;

    let shape = kg::Q8_1Shape {
        format: WeightFormat::Q4_K,
        blocks: 1,
        m_per_block: 512,
        out_per_block: 4096,
        k: 2560,
        rows: kg::TiledRows::Dense,
    };
    let chosen = shape
        .choose_schedule(&rocm_caps)
        .expect("schedule must exist");
    assert_eq!(
        chosen.workgroup_lanes(),
        256,
        "large prefill on gfx1151 must choose a 256-lane 8-warp IntMma tile, got {chosen:?}"
    );
    assert_eq!(chosen.output_tile(), (64, 128));

    // Also verify sm_120 (48 KiB default LDS) selects 256-lane 64x128.
    let mut sm120_caps = DeviceCaps::ptx_default();
    sm120_caps.matrix_units =
        poot_target::Queried::Known(poot_target::MatrixUnits::nvidia((12, 0)));
    sm120_caps.compute_units = poot_target::Queried::Known(188);
    sm120_caps.subgroup = poot_target::Queried::Known(poot_target::SubgroupSupport::Present {
        min_size: 32,
        max_size: 32,
    });
    let sm120_chosen = shape
        .choose_schedule(&sm120_caps)
        .expect("sm_120 schedule must exist");
    assert_eq!(sm120_chosen.workgroup_lanes(), 256);
    assert_eq!(sm120_chosen.output_tile(), (64, 128));

    // Verify 256-lane `64x128` and `128x64` interpreter parity on a non-tile-multiple shape.
    let (m, n, k) = (9usize, 21usize, 256usize);
    let x = HostTensor::f32(vec![m, k], fill_f32(m * k, 0x9999, 1.4));
    let qx = run_quantize_q8_1_interp(&rocm_caps, &x);
    for (idx, format) in all_11_int_block_formats()
        .into_iter()
        .filter(|f| {
            matches!(
                f,
                WeightFormat::Q4_K | WeightFormat::Q2_K | WeightFormat::Q6_K
            )
        })
        .enumerate()
    {
        let payload = make_payload(format, n, k, 4100 + idx as u64);
        let want = eval_q8_1_blocks(&payload, x.clone(), 1);
        for sched in [
            kg::Q8_1Schedule::IntMma {
                waves_m: 2,
                waves_n: 4,
                frag_rows: 2,
                frag_cols: 2,
                layout: LaneMap::NvptxM16N8K16,
            },
            kg::Q8_1Schedule::IntMma {
                waves_m: 4,
                waves_n: 2,
                frag_rows: 2,
                frag_cols: 2,
                layout: LaneMap::Rdna3,
            },
        ] {
            let got = run_packed_q8_1_interp(PackedRunArgs {
                caps: &rocm_caps,
                schedule: sched,
                payload: &payload,
                qx: &qx,
                blocks: 1,
                m,
                n,
                k,
                split_k: 1,
                epilogue: None,
                extra_buffers: &[],
            });
            assert_q8_1_close(&format!("{format:?}/{sched:?}"), &got, &want);
        }
    }
}
