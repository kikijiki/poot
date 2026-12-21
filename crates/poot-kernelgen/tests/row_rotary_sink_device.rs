//! Multi-backend codegen (SPIR-V, WGSL/naga, AMDGCN, NVPTX) and real GPU
//! hardware execution parity (ROCm, Vulkan VVL, wgpu) for multi-arm `RowSpec::FusedArms` kernels
//! covering RMSNorm + RoPE (partial & full) + in-place `WriteSlice` (F32, F16, BF16) and paged
//! `ScatterRows` (valid slot & `-1` padding sentinel) plus out-of-range GPU guard safety.

use std::path::PathBuf;

use poot_codegen::{CodegenTarget, compile as codegen_compile, compile_kernel, kernel_handle};
use poot_kernel_ir::{BinOp, MathOp, Ty};
use poot_kernelgen::{
    BodyLimits, FusedInput, FusedScalarOp, KernelRequest, KernelRowRotary, KernelRowSink,
    KernelSliceIndex, Layout, LeafId, RowArmSpec, RowArmsSpec, RowOp, RowReduce, RowSpec, RowValue,
    StepId, ViewOperand, generate,
};
use poot_runtime_common::BufferRole;
use poot_target::{AmdArch, Backend, BufferStorage, DeviceCaps};
use poot_tensor::DType;
use poot_test_util::device_caps::{default_caps_for, vulkan_rdna3_igpu, wgpu_rdna3_igpu};

const LIMITS: BodyLimits = BodyLimits {
    max_instructions: std::num::NonZeroUsize::new(100_000).unwrap(),
    max_locals: std::num::NonZeroUsize::new(100_000).unwrap(),
};

fn det_f32(len: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let u = ((s >> 40) as u32) as f32 / (1u32 << 24) as f32;
            (u - 0.5) * 2.0
        })
        .collect()
}

fn make_cos_sin(rot: usize, seed: u64) -> (Vec<f32>, Vec<f32>) {
    let angles = det_f32(rot, seed);
    let cos = angles.iter().map(|a| (a * 3.0).cos()).collect();
    let sin = angles.iter().map(|a| (a * 3.0).sin()).collect();
    (cos, sin)
}

fn ref_rmsnorm_row(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let d = x.len();
    let sum_sq: f32 = x.iter().map(|&v| v * v).sum();
    let inv = 1.0f32 / (sum_sq / (d as f32) + eps).sqrt();
    x.iter().zip(w).map(|(&xi, &wi)| xi * inv * wi).collect()
}

fn ref_rope_row(x: &[f32], cos: &[f32], sin: &[f32], rot: usize) -> Vec<f32> {
    let half = rot / 2;
    let mut out = x.to_vec();
    for j in 0..rot {
        if j < half {
            out[j] = x[j] * cos[j] + (-x[j + half]) * sin[j];
        } else {
            out[j] = x[j] * cos[j] + x[j - half] * sin[j];
        }
    }
    out
}

fn round_to_dtype(v: f32, dtype: DType) -> f32 {
    match dtype {
        DType::F32 => v,
        DType::F16 => poot_tensor::float::f16_to_f32(poot_tensor::float::f32_to_f16(v)),
        DType::BF16 => poot_tensor::float::bf16_to_f32(poot_tensor::float::f32_to_bf16(v)),
        other => panic!("unsupported dtype {other:?}"),
    }
}

fn rmsnorm_steps(x_leaf: LeafId, w_leaf: LeafId, d: usize, eps: f32) -> (Vec<RowOp>, RowValue) {
    let steps = vec![
        RowOp::Pointwise {
            op: FusedScalarOp::Binary(BinOp::Mul),
            inputs: vec![FusedInput::Leaf(x_leaf), FusedInput::Leaf(x_leaf)],
        },
        RowOp::Reduce {
            op: RowReduce::Sum,
            input: FusedInput::Step(StepId::new(0)),
        },
        RowOp::Pointwise {
            op: FusedScalarOp::Binary(BinOp::Mul),
            inputs: vec![
                FusedInput::Step(StepId::new(1)),
                FusedInput::Lit(1.0 / d as f32),
            ],
        },
        RowOp::Pointwise {
            op: FusedScalarOp::Binary(BinOp::Add),
            inputs: vec![FusedInput::Step(StepId::new(2)), FusedInput::Lit(eps)],
        },
        RowOp::Pointwise {
            op: FusedScalarOp::Math(MathOp::Sqrt),
            inputs: vec![FusedInput::Step(StepId::new(3))],
        },
        RowOp::Pointwise {
            op: FusedScalarOp::Recip,
            inputs: vec![FusedInput::Step(StepId::new(4))],
        },
        RowOp::Pointwise {
            op: FusedScalarOp::Binary(BinOp::Mul),
            inputs: vec![FusedInput::Leaf(x_leaf), FusedInput::Step(StepId::new(5))],
        },
        RowOp::Pointwise {
            op: FusedScalarOp::Binary(BinOp::Mul),
            inputs: vec![FusedInput::Step(StepId::new(6)), FusedInput::Leaf(w_leaf)],
        },
    ];
    (steps, RowValue::Step(StepId::new(7)))
}

/// Build a 3-arm Q/K/V contiguous-KV `RowArmsSpec`:
/// - Reads: 0=q, 1=qw, 2=k, 3=kw, 4=v, 5=cos, 6=sin, 7=pos (I32)
/// - Writes (side outputs first, primary last):
///   - arm 0 (side 0): K -> rmsnorm -> rope(rot) -> WriteSlice(k_cache [1, hkv, max_seq, d], axis=2)
///   - arm 1 (side 1): V -> WriteSlice(v_cache [1, hkv, max_seq, d], axis=2)
///   - arm 2 (primary): Q -> rmsnorm -> rope(rot) -> Dense [1, hq, 1, d]
fn build_contiguous_3arm_spec(
    hq: usize,
    hkv: usize,
    d: usize,
    rot: usize,
    max_seq: usize,
    kv_ty: Ty,
    subgroup_reduce: bool,
) -> RowArmsSpec {
    let view = |shape: Vec<usize>| ViewOperand {
        layout: Layout::contiguous(&shape),
        shape,
    };
    let (k_steps, k_val) = rmsnorm_steps(LeafId::new(2), LeafId::new(3), d, 1e-6);
    let (q_steps, q_val) = rmsnorm_steps(LeafId::new(0), LeafId::new(1), d, 1e-6);
    let width = d.next_power_of_two().clamp(32, 256);
    RowArmsSpec {
        n_cols: d,
        n_reads: 8,
        read_storage: vec![
            BufferStorage::f32(),
            BufferStorage::f32(),
            BufferStorage::f32(),
            BufferStorage::f32(),
            BufferStorage::f32(),
            BufferStorage::f32(),
            BufferStorage::f32(),
            BufferStorage::i32(),
        ],
        read_views: vec![
            view(vec![1, 1, hq, d]),
            view(vec![d]),
            view(vec![1, 1, hkv, d]),
            view(vec![d]),
            view(vec![1, hkv, 1, d]),
            view(vec![1, 1, 1, rot]),
            view(vec![1, 1, 1, rot]),
            view(vec![]),
        ],
        arms: vec![
            RowArmSpec {
                row_shape: vec![1, 1, hkv, d],
                num_rows: hkv,
                steps: k_steps,
                value: k_val,
                post_shape: vec![1, hkv, 1, d],
                rotary: Some(KernelRowRotary {
                    rot,
                    cos_read: LeafId::new(5),
                    sin_read: LeafId::new(6),
                }),
                sink: KernelRowSink::WriteSlice {
                    out_ty: kv_ty.clone(),
                    base_shape: vec![1, hkv, max_seq, d],
                    axis: 2,
                    index: KernelSliceIndex::Runtime(LeafId::new(7)),
                },
            },
            RowArmSpec {
                row_shape: vec![1, hkv, 1, d],
                num_rows: hkv,
                steps: Vec::new(),
                value: RowValue::Leaf(LeafId::new(4)),
                post_shape: vec![1, hkv, 1, d],
                rotary: None,
                sink: KernelRowSink::WriteSlice {
                    out_ty: kv_ty,
                    base_shape: vec![1, hkv, max_seq, d],
                    axis: 2,
                    index: KernelSliceIndex::Runtime(LeafId::new(7)),
                },
            },
            RowArmSpec {
                row_shape: vec![1, 1, hq, d],
                num_rows: hq,
                steps: q_steps,
                value: q_val,
                post_shape: vec![1, hq, 1, d],
                rotary: Some(KernelRowRotary {
                    rot,
                    cos_read: LeafId::new(5),
                    sin_read: LeafId::new(6),
                }),
                sink: KernelRowSink::Dense { out_ty: Ty::F32 },
            },
        ],
        width,
        subgroup_reduce,
    }
}

/// Build a 2-arm paged `ScatterRows` `RowArmsSpec`:
/// - Reads: 0=k, 1=v, 2=cos, 3=sin, 4=slots (I32 [1])
/// - Writes: arm 0 = v_pool, arm 1 = k_pool
fn build_paged_2arm_spec(
    hkv: usize,
    d: usize,
    rot: usize,
    pool_rows: usize,
    kv_ty: Ty,
) -> RowArmsSpec {
    let view = |shape: Vec<usize>| ViewOperand {
        layout: Layout::contiguous(&shape),
        shape,
    };
    RowArmsSpec {
        n_cols: d,
        n_reads: 5,
        read_storage: vec![
            BufferStorage::f32(),
            BufferStorage::f32(),
            BufferStorage::f32(),
            BufferStorage::f32(),
            BufferStorage::i32(),
        ],
        read_views: vec![
            view(vec![1, hkv, 1, d]),
            view(vec![1, hkv, d]),
            view(vec![1, 1, 1, rot]),
            view(vec![1, 1, 1, rot]),
            view(vec![1]),
        ],
        arms: vec![
            RowArmSpec {
                row_shape: vec![1, hkv, d],
                num_rows: hkv,
                steps: Vec::new(),
                value: RowValue::Leaf(LeafId::new(1)),
                post_shape: vec![1, hkv, d],
                rotary: None,
                sink: KernelRowSink::ScatterRows {
                    out_ty: kv_ty.clone(),
                    pool_rows,
                    slots_read: LeafId::new(4),
                },
            },
            RowArmSpec {
                row_shape: vec![1, hkv, 1, d],
                num_rows: hkv,
                steps: Vec::new(),
                value: RowValue::Leaf(LeafId::new(0)),
                post_shape: vec![1, hkv, 1, d],
                rotary: Some(KernelRowRotary {
                    rot,
                    cos_read: LeafId::new(2),
                    sin_read: LeafId::new(3),
                }),
                sink: KernelRowSink::ScatterRows {
                    out_ty: kv_ty,
                    pool_rows,
                    slots_read: LeafId::new(4),
                },
            },
        ],
        width: d.next_power_of_two().clamp(32, 256),
        subgroup_reduce: false,
    }
}

fn assert_close(label: &str, got: &[f32], expected: &[f32], tol: f32) {
    assert_eq!(got.len(), expected.len(), "{label}: len mismatch");
    for (i, (&a, &b)) in got.iter().zip(expected.iter()).enumerate() {
        assert!(
            a.is_finite() && b.is_finite(),
            "{label}[{i}]: non-finite got={a} expected={b}"
        );
        let diff = (a - b).abs();
        assert!(
            diff <= tol,
            "{label}[{i}]: got={a} expected={b} diff={diff} > tol={tol}"
        );
    }
}

fn work_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("poot_{tag}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn encode_kv_bytes(vals: &[f32], dtype: DType) -> Vec<u8> {
    match dtype {
        DType::F32 => vals.iter().flat_map(|f| f.to_le_bytes()).collect(),
        DType::F16 => vals
            .iter()
            .flat_map(|&f| poot_tensor::float::f32_to_f16(f).to_le_bytes())
            .collect(),
        DType::BF16 => vals
            .iter()
            .flat_map(|&f| poot_tensor::float::f32_to_bf16(f).to_le_bytes())
            .collect(),
        other => panic!("unsupported dtype {other:?}"),
    }
}

fn decode_kv_bytes(bytes: &[u8], dtype: DType) -> Vec<f32> {
    match dtype {
        DType::F32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect(),
        DType::F16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| poot_tensor::float::f16_to_f32(u16::from_le_bytes(c)))
            .collect(),
        DType::BF16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| poot_tensor::float::bf16_to_f32(u16::from_le_bytes(c)))
            .collect(),
        other => panic!("unsupported dtype {other:?}"),
    }
}

fn kv_storage(dtype: DType) -> BufferStorage {
    match dtype {
        DType::F32 => BufferStorage::f32(),
        DType::F16 => BufferStorage::f16(),
        DType::BF16 => BufferStorage::bf16(),
        other => panic!("unsupported {other:?}"),
    }
}

fn kv_ty(dtype: DType) -> Ty {
    match dtype {
        DType::F32 => Ty::F32,
        DType::F16 => Ty::F16,
        DType::BF16 => Ty::BF16,
        other => panic!("unsupported {other:?}"),
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "test reference oracle taking flat test inputs and mutable caches"
)]
fn ref_step_contiguous(
    hq: usize,
    hkv: usize,
    d: usize,
    rot: usize,
    max_seq: usize,
    kv_dtype: DType,
    q: &[f32],
    qw: &[f32],
    k: &[f32],
    kw: &[f32],
    v: &[f32],
    cos: &[f32],
    sin: &[f32],
    pos: i32,
    k_cache: &mut [f32],
    v_cache: &mut [f32],
) -> Vec<f32> {
    let mut q_out = vec![0.0f32; hq * d];
    for h in 0..hq {
        let row = ref_rmsnorm_row(&q[h * d..(h + 1) * d], qw, 1e-6);
        let rot_row = ref_rope_row(&row, cos, sin, rot);
        q_out[h * d..(h + 1) * d].copy_from_slice(&rot_row);
    }
    if pos >= 0 && (pos as usize) < max_seq {
        let p = pos as usize;
        for h in 0..hkv {
            let kn = ref_rmsnorm_row(&k[h * d..(h + 1) * d], kw, 1e-6);
            let kr = ref_rope_row(&kn, cos, sin, rot);
            let k_base = (h * max_seq + p) * d;
            for j in 0..d {
                k_cache[k_base + j] = round_to_dtype(kr[j], kv_dtype);
                v_cache[k_base + j] = round_to_dtype(v[h * d + j], kv_dtype);
            }
        }
    }
    q_out
}

#[test]
fn row_rotary_sink_codegen_all_targets() {
    let rocm_caps = default_caps_for(Backend::AmdGcn(AmdArch::gfx1151()));
    let wgpu_caps = wgpu_rdna3_igpu();
    let dir = work_dir("row_sink_codegen_all");

    for (label, spec, caps, targets) in [
        (
            "3arm_f32_rot64_lds",
            build_contiguous_3arm_spec(8, 2, 128, 64, 16, Ty::F32, false),
            &wgpu_caps,
            vec![
                CodegenTarget::SpirvVulkan,
                CodegenTarget::AmdGcn(AmdArch::gfx1151()),
                CodegenTarget::Nvptx,
            ],
        ),
        (
            "3arm_f16_rot128_lds",
            build_contiguous_3arm_spec(8, 2, 128, 128, 16, Ty::F16, false),
            &wgpu_caps,
            vec![
                CodegenTarget::SpirvVulkan,
                CodegenTarget::AmdGcn(AmdArch::gfx1151()),
                CodegenTarget::Nvptx,
            ],
        ),
        (
            "3arm_bf16_rot64_sg",
            build_contiguous_3arm_spec(8, 2, 128, 64, 16, Ty::BF16, true),
            &rocm_caps,
            vec![
                CodegenTarget::AmdGcn(AmdArch::gfx1151()),
                CodegenTarget::Nvptx,
            ],
        ),
        (
            "paged_2arm_f16",
            build_paged_2arm_spec(2, 64, 64, 8, Ty::F16),
            &wgpu_caps,
            vec![
                CodegenTarget::SpirvVulkan,
                CodegenTarget::AmdGcn(AmdArch::gfx1151()),
                CodegenTarget::Nvptx,
            ],
        ),
    ] {
        let generated = generate(&KernelRequest::Row(RowSpec::FusedArms(spec)), caps, &LIMITS)
            .unwrap_or_else(|e| panic!("{label}: generate failed: {e}"));
        generated
            .body
            .verify()
            .unwrap_or_else(|e| panic!("{label}: KIR verify failed: {e}"));
        for (ti, target) in targets.into_iter().enumerate() {
            let out_path = dir.join(format!("{label}_{ti}.bin"));
            codegen_compile(&generated.body, target, &out_path)
                .unwrap_or_else(|e| panic!("{label} on {target:?}: codegen failed: {e}"));
        }
    }
}

fn run_wgpu_contiguous(
    ctx: &poot_wgpu_runtime::WgpuContext,
    caps: &DeviceCaps,
    kv_dtype: DType,
    rot: usize,
) {
    let (hq, hkv, d, max_seq) = (8, 2, 128, 16);
    let spec = build_contiguous_3arm_spec(hq, hkv, d, rot, max_seq, kv_ty(kv_dtype), false);
    let generated = generate(&KernelRequest::Row(RowSpec::FusedArms(spec)), caps, &LIMITS).unwrap();
    generated.body.verify().unwrap();
    let dir = work_dir("row_sink_wgpu");
    let path = dir.join(format!("cont_{kv_dtype:?}_{rot}.spv"));
    let artifact = compile_kernel(&generated.body, Backend::SpirvVulkan, &path).unwrap();
    let kernel = kernel_handle(&generated.body, &artifact).unwrap();

    let upload = |role: BufferRole, storage: BufferStorage, elems: usize, bytes: &[u8]| {
        let buf = ctx.alloc_storage(role, storage, elems).unwrap();
        ctx.write_with(&buf, 0, bytes.len(), &mut |range, out| {
            out.copy_from_slice(&bytes[range]);
        })
        .unwrap();
        buf
    };

    let qw = det_f32(d, 42);
    let kw = det_f32(d, 43);
    let init_k = det_f32(hkv * max_seq * d, 100);
    let init_v = det_f32(hkv * max_seq * d, 200);
    let mut ref_k: Vec<f32> = init_k
        .iter()
        .map(|&v| round_to_dtype(v, kv_dtype))
        .collect();
    let mut ref_v: Vec<f32> = init_v
        .iter()
        .map(|&v| round_to_dtype(v, kv_dtype))
        .collect();
    let k_buf = upload(
        BufferRole::Output,
        kv_storage(kv_dtype),
        hkv * max_seq * d,
        &encode_kv_bytes(&init_k, kv_dtype),
    );
    let v_buf = upload(
        BufferRole::Output,
        kv_storage(kv_dtype),
        hkv * max_seq * d,
        &encode_kv_bytes(&init_v, kv_dtype),
    );
    let q_out_buf = ctx
        .alloc_storage(BufferRole::Output, BufferStorage::f32(), hq * d)
        .unwrap();
    let qw_buf = upload(
        BufferRole::Input,
        BufferStorage::f32(),
        d,
        &encode_kv_bytes(&qw, DType::F32),
    );
    let kw_buf = upload(
        BufferRole::Input,
        BufferStorage::f32(),
        d,
        &encode_kv_bytes(&kw, DType::F32),
    );

    let tol = if kv_dtype == DType::F32 { 1e-5 } else { 1e-2 };
    let key = format!("wgpu_cont_{kv_dtype:?}_{rot}");
    for (step_i, &pos) in [0i32, 1, 2, -3, 25].iter().enumerate() {
        let seed = 500 + step_i as u64 * 19;
        let q = det_f32(hq * d, seed + 1);
        let k = det_f32(hkv * d, seed + 2);
        let v = det_f32(hkv * d, seed + 3);
        let (cos, sin) = make_cos_sin(rot, seed + 4);
        let ref_q = ref_step_contiguous(
            hq, hkv, d, rot, max_seq, kv_dtype, &q, &qw, &k, &kw, &v, &cos, &sin, pos, &mut ref_k,
            &mut ref_v,
        );
        let q_buf = upload(
            BufferRole::Input,
            BufferStorage::f32(),
            hq * d,
            &encode_kv_bytes(&q, DType::F32),
        );
        let k_in_buf = upload(
            BufferRole::Input,
            BufferStorage::f32(),
            hkv * d,
            &encode_kv_bytes(&k, DType::F32),
        );
        let v_in_buf = upload(
            BufferRole::Input,
            BufferStorage::f32(),
            hkv * d,
            &encode_kv_bytes(&v, DType::F32),
        );
        let cos_buf = upload(
            BufferRole::Input,
            BufferStorage::f32(),
            rot,
            &encode_kv_bytes(&cos, DType::F32),
        );
        let sin_buf = upload(
            BufferRole::Input,
            BufferStorage::f32(),
            rot,
            &encode_kv_bytes(&sin, DType::F32),
        );
        let pos_buf = upload(
            BufferRole::Input,
            BufferStorage::i32(),
            1,
            &pos.to_le_bytes(),
        );
        ctx.submit_once(
            &key,
            &kernel,
            generated.body.workgroup_size,
            generated.launch.grid,
            &[
                &q_buf, &qw_buf, &k_in_buf, &kw_buf, &v_in_buf, &cos_buf, &sin_buf, &pos_buf,
                &k_buf, &v_buf,
            ],
            &q_out_buf,
        )
        .unwrap_or_else(|e| panic!("wgpu dispatch failed ({kv_dtype:?} rot={rot} pos={pos}): {e}"));
        let mut q_bytes = vec![0u8; hq * d * 4];
        let mut k_bytes = vec![0u8; hkv * max_seq * d * kv_dtype.byte_size()];
        let mut v_bytes = vec![0u8; hkv * max_seq * d * kv_dtype.byte_size()];
        ctx.read_bytes(&q_out_buf, &mut q_bytes).unwrap();
        ctx.read_bytes(&k_buf, &mut k_bytes).unwrap();
        ctx.read_bytes(&v_buf, &mut v_bytes).unwrap();
        assert_close(
            "wgpu q_out",
            &decode_kv_bytes(&q_bytes, DType::F32),
            &ref_q,
            1e-5,
        );
        assert_close(
            "wgpu k_cache",
            &decode_kv_bytes(&k_bytes, kv_dtype),
            &ref_k,
            tol,
        );
        assert_close(
            "wgpu v_cache",
            &decode_kv_bytes(&v_bytes, kv_dtype),
            &ref_v,
            tol,
        );
    }
}

#[test]
fn row_rotary_sink_device_wgpu() {
    use poot_wgpu_runtime::WgpuContext;
    let Some(ctx) = poot_runtime_common::device_skip::open_or_skip(
        poot_runtime_common::DeviceBackend::Wgpu,
        WgpuContext::new(),
    ) else {
        return;
    };
    let caps = wgpu_rdna3_igpu();
    run_wgpu_contiguous(&ctx, &caps, DType::F32, 64);
    run_wgpu_contiguous(&ctx, &caps, DType::F16, 128);

    // Paged ScatterRows on wgpu: valid slot=3, padding sentinel slot=-1, and out-of-range slot=99.
    let (hkv, d, rot, pool) = (2, 64, 64, 8);
    let spec = build_paged_2arm_spec(hkv, d, rot, pool, Ty::F32);
    let generated = generate(
        &KernelRequest::Row(RowSpec::FusedArms(spec)),
        &caps,
        &LIMITS,
    )
    .unwrap();
    generated.body.verify().unwrap();
    let dir = work_dir("row_sink_wgpu_paged");
    let artifact = compile_kernel(
        &generated.body,
        Backend::SpirvVulkan,
        &dir.join("paged.spv"),
    )
    .unwrap();
    let kernel = kernel_handle(&generated.body, &artifact).unwrap();
    let upload = |role: BufferRole, storage: BufferStorage, elems: usize, bytes: &[u8]| {
        let buf = ctx.alloc_storage(role, storage, elems).unwrap();
        ctx.write_with(&buf, 0, bytes.len(), &mut |range, out| {
            out.copy_from_slice(&bytes[range]);
        })
        .unwrap();
        buf
    };

    let mut ref_k = det_f32(pool * hkv * d, 300);
    let mut ref_v = det_f32(pool * hkv * d, 400);
    let k_buf = upload(
        BufferRole::Output,
        BufferStorage::f32(),
        pool * hkv * d,
        &encode_kv_bytes(&ref_k, DType::F32),
    );
    let v_buf = upload(
        BufferRole::Output,
        BufferStorage::f32(),
        pool * hkv * d,
        &encode_kv_bytes(&ref_v, DType::F32),
    );
    for &slot in &[3i32, -1i32, 99i32] {
        let k = det_f32(hkv * d, (slot as u64).wrapping_add(11));
        let v = det_f32(hkv * d, (slot as u64).wrapping_add(12));
        let (cos, sin) = make_cos_sin(rot, 99);
        if slot >= 0 && (slot as usize) < pool {
            for h in 0..hkv {
                let kr = ref_rope_row(&k[h * d..(h + 1) * d], &cos, &sin, rot);
                let base = (slot as usize * hkv + h) * d;
                ref_k[base..base + d].copy_from_slice(&kr);
                ref_v[base..base + d].copy_from_slice(&v[h * d..(h + 1) * d]);
            }
        }
        let k_in_buf = upload(
            BufferRole::Input,
            BufferStorage::f32(),
            hkv * d,
            &encode_kv_bytes(&k, DType::F32),
        );
        let v_in_buf = upload(
            BufferRole::Input,
            BufferStorage::f32(),
            hkv * d,
            &encode_kv_bytes(&v, DType::F32),
        );
        let cos_buf = upload(
            BufferRole::Input,
            BufferStorage::f32(),
            rot,
            &encode_kv_bytes(&cos, DType::F32),
        );
        let sin_buf = upload(
            BufferRole::Input,
            BufferStorage::f32(),
            rot,
            &encode_kv_bytes(&sin, DType::F32),
        );
        let slot_buf = upload(
            BufferRole::Input,
            BufferStorage::i32(),
            1,
            &slot.to_le_bytes(),
        );
        ctx.submit_once(
            "wgpu_paged_2arm",
            &kernel,
            generated.body.workgroup_size,
            generated.launch.grid,
            &[&k_in_buf, &v_in_buf, &cos_buf, &sin_buf, &slot_buf, &v_buf],
            &k_buf,
        )
        .unwrap();
        let mut k_bytes = vec![0u8; pool * hkv * d * 4];
        let mut v_bytes = vec![0u8; pool * hkv * d * 4];
        ctx.read_bytes(&k_buf, &mut k_bytes).unwrap();
        ctx.read_bytes(&v_buf, &mut v_bytes).unwrap();
        assert_close(
            "wgpu paged k",
            &decode_kv_bytes(&k_bytes, DType::F32),
            &ref_k,
            1e-5,
        );
        assert_close(
            "wgpu paged v",
            &decode_kv_bytes(&v_bytes, DType::F32),
            &ref_v,
            1e-5,
        );
    }
}

#[test]
fn row_rotary_sink_device_vulkan() {
    use poot_vulkan_runtime::VulkanContext;
    let Some(ctx) = poot_runtime_common::device_skip::open_or_skip(
        poot_runtime_common::DeviceBackend::Vulkan,
        VulkanContext::new(),
    ) else {
        return;
    };
    let caps = vulkan_rdna3_igpu();
    let dir = work_dir("row_sink_vulkan");

    for (kv_dtype, rot) in [(DType::F32, 64usize), (DType::F16, 128usize)] {
        let (hq, hkv, d, max_seq) = (8, 2, 128, 16);
        let spec = build_contiguous_3arm_spec(hq, hkv, d, rot, max_seq, kv_ty(kv_dtype), false);
        let generated = generate(
            &KernelRequest::Row(RowSpec::FusedArms(spec)),
            &caps,
            &LIMITS,
        )
        .unwrap();
        generated.body.verify().unwrap();
        let artifact = compile_kernel(
            &generated.body,
            Backend::SpirvVulkan,
            &dir.join(format!("vk_{kv_dtype:?}_{rot}.spv")),
        )
        .unwrap();
        let kernel = kernel_handle(&generated.body, &artifact).unwrap();
        let upload_bytes =
            |role: BufferRole, storage: BufferStorage, elems: usize, bytes: &[u8]| {
                let buf = ctx.alloc_storage(role, storage, elems).unwrap();
                buf.write_with(0, bytes.len(), &mut |range, out| {
                    out.copy_from_slice(&bytes[range]);
                })
                .unwrap();
                buf
            };

        let qw = det_f32(d, 42);
        let kw = det_f32(d, 43);
        let init_k = det_f32(hkv * max_seq * d, 100);
        let init_v = det_f32(hkv * max_seq * d, 200);
        let mut ref_k: Vec<f32> = init_k
            .iter()
            .map(|&v| round_to_dtype(v, kv_dtype))
            .collect();
        let mut ref_v: Vec<f32> = init_v
            .iter()
            .map(|&v| round_to_dtype(v, kv_dtype))
            .collect();
        let k_buf = upload_bytes(
            BufferRole::Output,
            kv_storage(kv_dtype),
            hkv * max_seq * d,
            &encode_kv_bytes(&init_k, kv_dtype),
        );
        let v_buf = upload_bytes(
            BufferRole::Output,
            kv_storage(kv_dtype),
            hkv * max_seq * d,
            &encode_kv_bytes(&init_v, kv_dtype),
        );
        let q_out_buf = ctx
            .alloc_storage(BufferRole::Output, BufferStorage::f32(), hq * d)
            .unwrap();
        let qw_buf = upload_bytes(
            BufferRole::Input,
            BufferStorage::f32(),
            d,
            &encode_kv_bytes(&qw, DType::F32),
        );
        let kw_buf = upload_bytes(
            BufferRole::Input,
            BufferStorage::f32(),
            d,
            &encode_kv_bytes(&kw, DType::F32),
        );

        let tol = if kv_dtype == DType::F32 { 1e-5 } else { 1e-2 };
        for (step_i, &pos) in [0i32, 1, 2, -3, 25].iter().enumerate() {
            let seed = 600 + step_i as u64 * 23;
            let q = det_f32(hq * d, seed + 1);
            let k = det_f32(hkv * d, seed + 2);
            let v = det_f32(hkv * d, seed + 3);
            let (cos, sin) = make_cos_sin(rot, seed + 4);
            let ref_q = ref_step_contiguous(
                hq, hkv, d, rot, max_seq, kv_dtype, &q, &qw, &k, &kw, &v, &cos, &sin, pos,
                &mut ref_k, &mut ref_v,
            );
            let q_buf = upload_bytes(
                BufferRole::Input,
                BufferStorage::f32(),
                hq * d,
                &encode_kv_bytes(&q, DType::F32),
            );
            let k_in_buf = upload_bytes(
                BufferRole::Input,
                BufferStorage::f32(),
                hkv * d,
                &encode_kv_bytes(&k, DType::F32),
            );
            let v_in_buf = upload_bytes(
                BufferRole::Input,
                BufferStorage::f32(),
                hkv * d,
                &encode_kv_bytes(&v, DType::F32),
            );
            let cos_buf = upload_bytes(
                BufferRole::Input,
                BufferStorage::f32(),
                rot,
                &encode_kv_bytes(&cos, DType::F32),
            );
            let sin_buf = upload_bytes(
                BufferRole::Input,
                BufferStorage::f32(),
                rot,
                &encode_kv_bytes(&sin, DType::F32),
            );
            let pos_buf = upload_bytes(
                BufferRole::Input,
                BufferStorage::i32(),
                1,
                &pos.to_le_bytes(),
            );
            ctx.dispatch(
                &kernel,
                generated.body.workgroup_size,
                generated.launch.grid,
                &[
                    &q_buf, &qw_buf, &k_in_buf, &kw_buf, &v_in_buf, &cos_buf, &sin_buf, &pos_buf,
                    &k_buf, &v_buf, &q_out_buf,
                ],
            )
            .unwrap();
            let mut q_bytes = vec![0u8; hq * d * 4];
            let mut k_bytes = vec![0u8; hkv * max_seq * d * kv_dtype.byte_size()];
            let mut v_bytes = vec![0u8; hkv * max_seq * d * kv_dtype.byte_size()];
            q_out_buf.read_bytes(&mut q_bytes).unwrap();
            k_buf.read_bytes(&mut k_bytes).unwrap();
            v_buf.read_bytes(&mut v_bytes).unwrap();
            assert_close(
                "vulkan q_out",
                &decode_kv_bytes(&q_bytes, DType::F32),
                &ref_q,
                1e-5,
            );
            assert_close(
                "vulkan k_cache",
                &decode_kv_bytes(&k_bytes, kv_dtype),
                &ref_k,
                tol,
            );
            assert_close(
                "vulkan v_cache",
                &decode_kv_bytes(&v_bytes, kv_dtype),
                &ref_v,
                tol,
            );
        }
    }
}

#[test]
fn row_rotary_sink_device_rocm() {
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
    let arch = poot_target::AmdArch::from_isa_name(ctx.isa_name(), ctx.wavefront())
        .expect("classify arch");
    let backend = Backend::AmdGcn(arch);
    let caps = default_caps_for(backend);
    let dir = work_dir("row_sink_rocm");

    for (kv_dtype, rot) in [
        (DType::F32, 64usize),
        (DType::F16, 128usize),
        (DType::BF16, 64usize),
    ] {
        let (hq, hkv, d, max_seq) = (8, 2, 128, 16);
        let spec = build_contiguous_3arm_spec(hq, hkv, d, rot, max_seq, kv_ty(kv_dtype), true);
        let generated = generate(
            &KernelRequest::Row(RowSpec::FusedArms(spec)),
            &caps,
            &LIMITS,
        )
        .unwrap();
        generated.body.verify().unwrap();
        let artifact = compile_kernel(
            &generated.body,
            backend,
            &dir.join(format!("rocm_{kv_dtype:?}_{rot}.hsaco")),
        )
        .unwrap();
        let compiled = kernel_handle(&generated.body, &artifact).unwrap();
        let module = ctx.load_hsaco(&compiled).unwrap();
        let kernel = ctx.lookup_kernel(&module, compiled.entry_point()).unwrap();

        let upload_bytes =
            |role: BufferRole, storage: BufferStorage, elems: usize, bytes: &[u8]| {
                let buf = ctx.allocate(role, storage, elems).unwrap();
                ctx.write_with(&buf, 0, bytes.len(), &mut |range, out| {
                    out.copy_from_slice(&bytes[range]);
                })
                .unwrap();
                buf
            };

        let qw = det_f32(d, 42);
        let kw = det_f32(d, 43);
        let init_k = det_f32(hkv * max_seq * d, 100);
        let init_v = det_f32(hkv * max_seq * d, 200);
        let mut ref_k: Vec<f32> = init_k
            .iter()
            .map(|&v| round_to_dtype(v, kv_dtype))
            .collect();
        let mut ref_v: Vec<f32> = init_v
            .iter()
            .map(|&v| round_to_dtype(v, kv_dtype))
            .collect();
        let kv_st = kv_storage(kv_dtype);
        let k_buf = upload_bytes(
            BufferRole::Output,
            kv_st,
            hkv * max_seq * d,
            &encode_kv_bytes(&init_k, kv_dtype),
        );
        let v_buf = upload_bytes(
            BufferRole::Output,
            kv_st,
            hkv * max_seq * d,
            &encode_kv_bytes(&init_v, kv_dtype),
        );
        let q_out_buf = ctx
            .allocate(BufferRole::Output, BufferStorage::f32(), hq * d)
            .unwrap();
        let qw_buf = upload_bytes(
            BufferRole::Input,
            BufferStorage::f32(),
            d,
            &encode_kv_bytes(&qw, DType::F32),
        );
        let kw_buf = upload_bytes(
            BufferRole::Input,
            BufferStorage::f32(),
            d,
            &encode_kv_bytes(&kw, DType::F32),
        );

        let tol = match kv_dtype {
            DType::F32 => 1e-5,
            DType::F16 => 1e-2,
            DType::BF16 => 2e-2,
            _ => unreachable!(),
        };
        let elements = [
            BufferStorage::f32().element(),
            BufferStorage::f32().element(),
            BufferStorage::f32().element(),
            BufferStorage::f32().element(),
            BufferStorage::f32().element(),
            BufferStorage::f32().element(),
            BufferStorage::f32().element(),
            BufferStorage::i32().element(),
            kv_st.element(),
            kv_st.element(),
            BufferStorage::f32().element(),
        ];
        let wg = generated.body.workgroup_size;
        let grid = generated.launch.grid;
        for (step_i, &pos) in [0i32, 1, 2, -3, 25].iter().enumerate() {
            let seed = 700 + step_i as u64 * 29;
            let q = det_f32(hq * d, seed + 1);
            let k = det_f32(hkv * d, seed + 2);
            let v = det_f32(hkv * d, seed + 3);
            let (cos, sin) = make_cos_sin(rot, seed + 4);
            let ref_q = ref_step_contiguous(
                hq, hkv, d, rot, max_seq, kv_dtype, &q, &qw, &k, &kw, &v, &cos, &sin, pos,
                &mut ref_k, &mut ref_v,
            );
            let q_buf = upload_bytes(
                BufferRole::Input,
                BufferStorage::f32(),
                hq * d,
                &encode_kv_bytes(&q, DType::F32),
            );
            let k_in_buf = upload_bytes(
                BufferRole::Input,
                BufferStorage::f32(),
                hkv * d,
                &encode_kv_bytes(&k, DType::F32),
            );
            let v_in_buf = upload_bytes(
                BufferRole::Input,
                BufferStorage::f32(),
                hkv * d,
                &encode_kv_bytes(&v, DType::F32),
            );
            let cos_buf = upload_bytes(
                BufferRole::Input,
                BufferStorage::f32(),
                rot,
                &encode_kv_bytes(&cos, DType::F32),
            );
            let sin_buf = upload_bytes(
                BufferRole::Input,
                BufferStorage::f32(),
                rot,
                &encode_kv_bytes(&sin, DType::F32),
            );
            let pos_buf = upload_bytes(
                BufferRole::Input,
                BufferStorage::i32(),
                1,
                &pos.to_le_bytes(),
            );
            let buffers = [
                &q_buf, &qw_buf, &k_in_buf, &kw_buf, &v_in_buf, &cos_buf, &sin_buf, &pos_buf,
                &k_buf, &v_buf, &q_out_buf,
            ];
            let slots: Vec<_> = buffers
                .iter()
                .map(|b| KernargSlot::at_base(b, b.elem_count() as u64))
                .collect();
            let kernarg = ctx.bind_kernarg(&kernel, &slots).unwrap();
            ctx.dispatch(
                &kernel,
                &kernarg,
                &elements,
                (grid[0], grid[1], grid[2]),
                (wg[0], wg[1], wg[2]),
            )
            .unwrap();
            let mut q_bytes = vec![0u8; hq * d * 4];
            let mut k_bytes = vec![0u8; hkv * max_seq * d * kv_dtype.byte_size()];
            let mut v_bytes = vec![0u8; hkv * max_seq * d * kv_dtype.byte_size()];
            ctx.read_bytes(&q_out_buf, &mut q_bytes).unwrap();
            ctx.read_bytes(&k_buf, &mut k_bytes).unwrap();
            ctx.read_bytes(&v_buf, &mut v_bytes).unwrap();
            assert_close(
                "rocm q_out",
                &decode_kv_bytes(&q_bytes, DType::F32),
                &ref_q,
                1e-5,
            );
            assert_close(
                "rocm k_cache",
                &decode_kv_bytes(&k_bytes, kv_dtype),
                &ref_k,
                tol,
            );
            assert_close(
                "rocm v_cache",
                &decode_kv_bytes(&v_bytes, kv_dtype),
                &ref_v,
                tol,
            );
        }
    }
}
