//! Post-projection `[FusedRow ->] [Rope ->] [InPlace WriteSlice / ScatterRows]`
//! vertical and horizontal multi-arm fusion tests, Tier-1 `to_bits` oracle parity, near-miss
//! refusals, metamorphic invariance, and multi-target codegen checks.

use std::collections::HashMap;

use poot_codegen::{CodegenTarget, compile as codegen_compile};
use poot_eval::{EvalError, EvalOptions, IndexFaultKind, Value, eval};
use poot_graph_ir::{
    Atom, Builder, ElementwiseBinOp, Graph, OpKind, Outputs, RowStep, Scalar, Slot, StateRole,
    TensorType, ValueId, ops,
};
use poot_graph_plan::{CompileLimits, CompileOptions, PlanError, Target, compile};
use poot_target::{AmdArch, Backend};
use poot_tensor::{DType, HostTensor};
use poot_test_util::device_caps::{default_caps_for, vulkan_rdna3_igpu, wgpu_rdna3_igpu};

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

fn host_of_dtype(shape: Vec<usize>, dtype: DType, f32s: Vec<f32>) -> HostTensor {
    match dtype {
        DType::F32 => HostTensor::f32(shape, f32s),
        DType::F16 => HostTensor::f16(
            shape,
            f32s.iter()
                .map(|&v| poot_tensor::float::f32_to_f16(v))
                .collect(),
        ),
        DType::BF16 => HostTensor::bf16(
            shape,
            f32s.iter()
                .map(|&v| poot_tensor::float::f32_to_bf16(v))
                .collect(),
        ),
        other => panic!("unexpected kv dtype {other:?}"),
    }
}

fn value_bits(v: &Value) -> Vec<u32> {
    let Value::Host(t) = v else {
        panic!("expected host value");
    };
    match t.dtype() {
        DType::F32 => t.to_f32().unwrap().iter().map(|f| f.to_bits()).collect(),
        DType::F16 | DType::BF16 => t.to_f32().unwrap().iter().map(|f| f.to_bits()).collect(),
        other => panic!("unexpected dtype {other:?}"),
    }
}

struct ContiguousFixture {
    graph: Graph,
    q_in: ValueId,
    k_in: ValueId,
    v_in: ValueId,
    qw_in: Option<ValueId>,
    kw_in: Option<ValueId>,
    cos_in: ValueId,
    sin_in: ValueId,
    pos_in: ValueId,
    k_state: ValueId,
    v_state: ValueId,
    k_out: ValueId,
    v_out: ValueId,
}

#[derive(Clone, Copy)]
struct ContiguousCfg {
    hq: usize,
    hkv: usize,
    d: usize,
    rot: usize,
    max_seq: usize,
    kv_dtype: DType,
    with_norm: bool,
    explicit_cast: bool,
    order_vkq: bool,
}

#[derive(Debug, PartialEq, Eq)]
struct ContiguousBits {
    q: Vec<u32>,
    k: Vec<u32>,
    v: Vec<u32>,
}

fn build_contiguous_block(cfg: ContiguousCfg) -> ContiguousFixture {
    let ContiguousCfg {
        hq,
        hkv,
        d,
        rot,
        max_seq,
        kv_dtype,
        with_norm,
        explicit_cast,
        order_vkq,
    } = cfg;
    let b = Builder::for_tests();
    let q_in = b
        .slot(Slot::Activation, TensorType::f32(vec![1, 1, hq, d]))
        .unwrap();
    let k_in = b
        .slot(Slot::Activation, TensorType::f32(vec![1, 1, hkv, d]))
        .unwrap();
    let v_in = b
        .slot(Slot::Activation, TensorType::f32(vec![1, 1, hkv, d]))
        .unwrap();
    let (qw_in, kw_in) = if with_norm {
        let qw = b.constant("q_norm.w", TensorType::f32(vec![d])).unwrap();
        let kw = b.constant("k_norm.w", TensorType::f32(vec![d])).unwrap();
        (Some(qw), Some(kw))
    } else {
        (None, None)
    };
    let cos_in = b
        .slot(Slot::Activation, TensorType::f32(vec![1, 1, 1, rot]))
        .unwrap();
    let sin_in = b
        .slot(Slot::Activation, TensorType::f32(vec![1, 1, 1, rot]))
        .unwrap();
    let pos_in = b
        .slot_named(Slot::Pos, "pos", TensorType::new(vec![], DType::I32))
        .unwrap();
    let k_state = b
        .state_input(
            "kv.l0.k",
            TensorType::new(vec![1, hkv, max_seq, d], kv_dtype),
            StateRole::Positional { axis: 2 },
        )
        .unwrap();
    let v_state = b
        .state_input(
            "kv.l0.v",
            TensorType::new(vec![1, hkv, max_seq, d], kv_dtype),
            StateRole::Positional { axis: 2 },
        )
        .unwrap();

    let (q_out, k_out, v_out) = {
        let _layer = b.layer_scope(0);
        let build_q = || -> poot_graph_ir::Traced {
            let qn = match qw_in {
                Some(qw) => ops::rmsnorm(&b, q_in, qw, 1e-6).unwrap(),
                None => q_in,
            };
            let qr = b.reshape(qn, vec![1, hq, 1, d]).unwrap();
            ops::rope_partial(&b, qr, cos_in, sin_in, d, rot, 3).unwrap()
        };
        let build_k = || -> poot_graph_ir::Traced {
            let kn = match kw_in {
                Some(kw) => ops::rmsnorm(&b, k_in, kw, 1e-6).unwrap(),
                None => k_in,
            };
            let kr = b.reshape(kn, vec![1, hkv, 1, d]).unwrap();
            let krope = ops::rope_partial(&b, kr, cos_in, sin_in, d, rot, 3).unwrap();
            let ksrc = if explicit_cast && kv_dtype != DType::F32 {
                b.cast(krope, kv_dtype).unwrap()
            } else {
                krope
            };
            b.dynamic_update_slice_dyn(k_state, ksrc, pos_in, 2)
                .unwrap()
        };
        let build_v = || -> poot_graph_ir::Traced {
            let vr = b.reshape(v_in, vec![1, hkv, 1, d]).unwrap();
            let vsrc = if explicit_cast && kv_dtype != DType::F32 {
                b.cast(vr, kv_dtype).unwrap()
            } else {
                vr
            };
            b.dynamic_update_slice_dyn(v_state, vsrc, pos_in, 2)
                .unwrap()
        };

        if order_vkq {
            let vo = build_v();
            let ko = build_k();
            let qo = build_q();
            (qo, ko, vo)
        } else {
            let qo = build_q();
            let ko = build_k();
            let vo = build_v();
            (qo, ko, vo)
        }
    };

    let graph = b
        .finish(Outputs::new(q_out).with_state(&[(k_state, k_out), (v_state, v_out)]))
        .unwrap();
    ContiguousFixture {
        graph,
        q_in: q_in.id(),
        k_in: k_in.id(),
        v_in: v_in.id(),
        qw_in: qw_in.map(|t| t.id()),
        kw_in: kw_in.map(|t| t.id()),
        cos_in: cos_in.id(),
        sin_in: sin_in.id(),
        pos_in: pos_in.id(),
        k_state: k_state.id(),
        v_state: v_state.id(),
        k_out: k_out.id(),
        v_out: v_out.id(),
    }
}

fn eval_contiguous(
    g: &Graph,
    f: &ContiguousFixture,
    cfg: ContiguousCfg,
    steps: &[i32],
) -> Result<ContiguousBits, EvalError> {
    let ContiguousCfg {
        hq,
        hkv,
        d,
        rot,
        max_seq,
        kv_dtype,
        ..
    } = cfg;
    let mut k_buf = host_of_dtype(
        vec![1, hkv, max_seq, d],
        kv_dtype,
        det_f32(hkv * max_seq * d, 100),
    );
    let mut v_buf = host_of_dtype(
        vec![1, hkv, max_seq, d],
        kv_dtype,
        det_f32(hkv * max_seq * d, 200),
    );
    let mut last_q = Vec::new();
    for (step_i, &pos) in steps.iter().enumerate() {
        let seed = 1000 + step_i as u64 * 17;
        let (cos, sin) = make_cos_sin(rot, seed + 5);
        let mut inputs = HashMap::new();
        inputs.insert(
            f.q_in,
            Value::Host(HostTensor::f32(
                vec![1, 1, hq, d],
                det_f32(hq * d, seed + 1),
            )),
        );
        inputs.insert(
            f.k_in,
            Value::Host(HostTensor::f32(
                vec![1, 1, hkv, d],
                det_f32(hkv * d, seed + 2),
            )),
        );
        inputs.insert(
            f.v_in,
            Value::Host(HostTensor::f32(
                vec![1, 1, hkv, d],
                det_f32(hkv * d, seed + 3),
            )),
        );
        if let Some(qw) = f.qw_in {
            inputs.insert(qw, Value::Host(HostTensor::f32(vec![d], det_f32(d, 42))));
        }
        if let Some(kw) = f.kw_in {
            inputs.insert(kw, Value::Host(HostTensor::f32(vec![d], det_f32(d, 43))));
        }
        inputs.insert(
            f.cos_in,
            Value::Host(HostTensor::f32(vec![1, 1, 1, rot], cos)),
        );
        inputs.insert(
            f.sin_in,
            Value::Host(HostTensor::f32(vec![1, 1, 1, rot], sin)),
        );
        inputs.insert(f.pos_in, Value::Host(HostTensor::i32(vec![], vec![pos])));
        inputs.insert(f.k_state, Value::Host(k_buf.clone()));
        inputs.insert(f.v_state, Value::Host(v_buf.clone()));
        let out = eval(g, &inputs, EvalOptions::default())?;
        last_q = value_bits(&out.output);
        let Value::Host(k_next) = out.state[0].clone() else {
            panic!("host k");
        };
        let Value::Host(v_next) = out.state[1].clone() else {
            panic!("host v");
        };
        k_buf = k_next;
        v_buf = v_next;
    }
    Ok(ContiguousBits {
        q: last_q,
        k: value_bits(&Value::Host(k_buf)),
        v: value_bits(&Value::Host(v_buf)),
    })
}

#[test]
fn full_three_arm_norm_rope_kv_block_fuses_to_one_dispatch_and_is_bit_exact() {
    let rocm = Target::Gpu {
        backend: Backend::AmdGcn(AmdArch::gfx1151()),
        caps: default_caps_for(Backend::AmdGcn(AmdArch::gfx1151())),
    };
    let opts = CompileOptions::new(CompileLimits::STANDARD);
    for (rot, kv_dtype, explicit_cast) in [
        (64usize, DType::BF16, true),
        (128usize, DType::BF16, false),
        (64usize, DType::F16, true),
        (128usize, DType::F32, false),
    ] {
        let cfg = ContiguousCfg {
            hq: 8,
            hkv: 2,
            d: 128,
            rot,
            max_seq: 17,
            kv_dtype,
            with_norm: true,
            explicit_cast,
            order_vkq: false,
        };
        let f = build_contiguous_block(cfg);
        let program = compile(&f.graph, &rocm, &opts).expect("compile succeeds");
        assert!(
            program.passes().any(|p| p == "fuse_row_rotary_sinks"),
            "fuse_row_rotary_sinks must fire for rot={rot} kv_dtype={kv_dtype:?}"
        );
        let dispatched: Vec<_> = program
            .planned()
            .filter(|(_, p)| !p.dispatches().is_empty())
            .collect();
        assert_eq!(
            dispatched.len(),
            1,
            "entire 6-op Q/K/V post-projection block must fuse into 1 dispatch (rot={rot}, {kv_dtype:?}), got {}",
            dispatched.len()
        );
        let OpKind::FusedRow(region) = &dispatched[0].0.op else {
            panic!("expected FusedRow, got {:?}", dispatched[0].0.op);
        };
        assert_eq!(
            region.side_outputs.len(),
            2,
            "must have 2 side outputs (K, V)"
        );
        assert_eq!(
            program.state_commit().inplace.get(&f.k_out),
            Some(&f.k_state),
            "k_state must be donated in place"
        );
        assert_eq!(
            program.state_commit().inplace.get(&f.v_out),
            Some(&f.v_state),
            "v_state must be donated in place"
        );
        assert!(
            program.state_commit().copies.is_empty(),
            "zero explicit state copies expected"
        );

        // Tier-1 to_bits oracle parity over multi-step decode positions 0, 1, 2.
        let ref_out = eval_contiguous(&f.graph, &f, cfg, &[0, 1, 2]).expect("unfused eval");
        let opt_out = eval_contiguous(program.graph(), &f, cfg, &[0, 1, 2]).expect("compiled eval");
        assert_eq!(opt_out.q, ref_out.q, "q_out bits must match bit-for-bit");
        assert_eq!(opt_out.k, ref_out.k, "k_cache bits must match bit-for-bit");
        assert_eq!(opt_out.v, ref_out.v, "v_cache bits must match bit-for-bit");

        // Verify KIR body compiles cleanly across AMDGCN, NVPTX, and (for F32/F16) SPIR-V.
        let body = dispatched[0].1.single().unwrap().body();
        body.verify().expect("KIR verify");
        let dir = std::env::temp_dir().join(format!("poot_row_sink_plan_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        codegen_compile(
            body,
            CodegenTarget::AmdGcn(AmdArch::gfx1151()),
            &dir.join(format!("row_{rot}_{kv_dtype:?}.hsaco")),
        )
        .expect("AMDGCN codegen");
        codegen_compile(
            body,
            CodegenTarget::Nvptx,
            &dir.join(format!("row_{rot}_{kv_dtype:?}.ptx")),
        )
        .expect("NVPTX codegen");
        if kv_dtype != DType::BF16 {
            codegen_compile(
                body,
                CodegenTarget::SpirvVulkan,
                &dir.join(format!("row_{rot}_{kv_dtype:?}.spv")),
            )
            .expect("SPIR-V codegen");
        }
    }
}

#[test]
fn norm_free_three_arm_block_fuses_to_one_dispatch_and_metamorphic_order_matches() {
    let rocm = Target::Gpu {
        backend: Backend::AmdGcn(AmdArch::gfx1151()),
        caps: default_caps_for(Backend::AmdGcn(AmdArch::gfx1151())),
    };
    let opts = CompileOptions::new(CompileLimits::STANDARD);

    let cfg_qkv = ContiguousCfg {
        hq: 8,
        hkv: 2,
        d: 64,
        rot: 64,
        max_seq: 17,
        kv_dtype: DType::F16,
        with_norm: false,
        explicit_cast: false,
        order_vkq: false,
    };
    let cfg_vkq = ContiguousCfg {
        order_vkq: true,
        ..cfg_qkv
    };
    let f_qkv = build_contiguous_block(cfg_qkv);
    let f_vkq = build_contiguous_block(cfg_vkq);

    let p_qkv = compile(&f_qkv.graph, &rocm, &opts).expect("compile qkv");
    let p_vkq = compile(&f_vkq.graph, &rocm, &opts).expect("compile vkq");

    for (label, p, f) in [("qkv", &p_qkv, &f_qkv), ("vkq", &p_vkq, &f_vkq)] {
        let dispatched: Vec<_> = p
            .planned()
            .filter(|(_, plan)| !plan.dispatches().is_empty())
            .collect();
        assert_eq!(
            dispatched.len(),
            1,
            "{label}: norm-free 3-arm block must be 1 dispatch"
        );
        assert_eq!(p.state_commit().inplace.get(&f.k_out), Some(&f.k_state));
        assert_eq!(p.state_commit().inplace.get(&f.v_out), Some(&f.v_state));
    }

    let out_ref = eval_contiguous(&f_qkv.graph, &f_qkv, cfg_qkv, &[0, 3]).expect("ref eval");
    let out_qkv = eval_contiguous(p_qkv.graph(), &f_qkv, cfg_qkv, &[0, 3]).expect("qkv eval");
    let out_vkq = eval_contiguous(p_vkq.graph(), &f_vkq, cfg_vkq, &[0, 3]).expect("vkq eval");
    assert_eq!(out_qkv, out_ref, "qkv compiled bits must match unfused");
    assert_eq!(
        out_vkq, out_ref,
        "vkq permuted order must match bit-for-bit"
    );
}

#[test]
fn single_arm_vertical_norm_rope_fuses_to_one_dispatch() {
    let b = Builder::for_tests();
    let x = b
        .slot(Slot::Activation, TensorType::f32(vec![1, 4, 1, 64]))
        .unwrap();
    let w = b.constant("w", TensorType::f32(vec![64])).unwrap();
    let cos = b
        .slot(Slot::Activation, TensorType::f32(vec![1, 1, 1, 32]))
        .unwrap();
    let sin = b
        .slot(Slot::Activation, TensorType::f32(vec![1, 1, 1, 32]))
        .unwrap();
    let out = {
        let _layer = b.layer_scope(0);
        let n = ops::rmsnorm(&b, x, w, 1e-6).unwrap();
        ops::rope_partial(&b, n, cos, sin, 64, 32, 3).unwrap()
    };
    let g = b.finish(out).unwrap();
    let wgpu = Target::Gpu {
        backend: Backend::SpirvVulkan,
        caps: wgpu_rdna3_igpu(),
    };
    let prog = compile(&g, &wgpu, &CompileOptions::new(CompileLimits::STANDARD)).unwrap();
    let dispatched: Vec<_> = prog
        .planned()
        .filter(|(_, p)| !p.dispatches().is_empty())
        .collect();
    assert_eq!(
        dispatched.len(),
        1,
        "single-arm norm->rope must be 1 dispatch"
    );
    let (cos_d, sin_d) = make_cos_sin(32, 77);
    let inputs = HashMap::from([
        (
            x.id(),
            Value::Host(HostTensor::f32(vec![1, 4, 1, 64], det_f32(4 * 64, 11))),
        ),
        (
            w.id(),
            Value::Host(HostTensor::f32(vec![64], det_f32(64, 12))),
        ),
        (
            cos.id(),
            Value::Host(HostTensor::f32(vec![1, 1, 1, 32], cos_d)),
        ),
        (
            sin.id(),
            Value::Host(HostTensor::f32(vec![1, 1, 1, 32], sin_d)),
        ),
    ]);
    let ref_v = eval(&g, &inputs, EvalOptions::default()).unwrap();
    let opt_v = eval(prog.graph(), &inputs, EvalOptions::default()).unwrap();
    assert_eq!(value_bits(&opt_v.output), value_bits(&ref_v.output));
}

#[test]
fn paged_scatter_three_arm_fuses_and_matches_valid_and_padding_slots() {
    let (hq, hkv, d, rot, pool) = (4, 2, 64, 64, 8);
    let b = Builder::for_tests();
    let q_in = b
        .slot(Slot::Activation, TensorType::f32(vec![1, hq, 1, d]))
        .unwrap();
    let k_in = b
        .slot(Slot::Activation, TensorType::f32(vec![1, hkv, 1, d]))
        .unwrap();
    let v_in = b
        .slot(Slot::Activation, TensorType::f32(vec![1, hkv, 1, d]))
        .unwrap();
    let qw = b.constant("qw", TensorType::f32(vec![d])).unwrap();
    let kw = b.constant("kw", TensorType::f32(vec![d])).unwrap();
    let cos = b
        .slot(Slot::Activation, TensorType::f32(vec![1, 1, 1, rot]))
        .unwrap();
    let sin = b
        .slot(Slot::Activation, TensorType::f32(vec![1, 1, 1, rot]))
        .unwrap();
    let write_slots = b.write_map("write", 1, pool).unwrap();
    let k_pool = b
        .state_input(
            "kv.pool.l0.k",
            TensorType::f32(vec![pool, hkv, d]),
            StateRole::Positional { axis: 0 },
        )
        .unwrap();
    let v_pool = b
        .state_input(
            "kv.pool.l0.v",
            TensorType::f32(vec![pool, hkv, d]),
            StateRole::Positional { axis: 0 },
        )
        .unwrap();

    let (q_out, k_out, v_out) = {
        let _layer = b.layer_scope(0);
        let qn = ops::rmsnorm(&b, q_in, qw, 1e-6).unwrap();
        let qo = ops::rope_partial(&b, qn, cos, sin, d, rot, 3).unwrap();
        let kn = ops::rmsnorm(&b, k_in, kw, 1e-6).unwrap();
        let kr = ops::rope_partial(&b, kn, cos, sin, d, rot, 3).unwrap();
        let kf = b
            .reshape(b.transpose(kr, vec![0, 2, 1, 3]).unwrap(), vec![1, hkv, d])
            .unwrap();
        let ko = b.scatter_update(k_pool, kf, write_slots).unwrap();
        let vf = b
            .reshape(
                b.transpose(v_in, vec![0, 2, 1, 3]).unwrap(),
                vec![1, hkv, d],
            )
            .unwrap();
        let vo = b.scatter_update(v_pool, vf, write_slots).unwrap();
        (qo, ko, vo)
    };
    let g = b
        .finish(Outputs::new(q_out).with_state(&[(k_pool, k_out), (v_pool, v_out)]))
        .unwrap();

    let vulkan = Target::Gpu {
        backend: Backend::SpirvVulkan,
        caps: vulkan_rdna3_igpu(),
    };
    let prog = compile(&g, &vulkan, &CompileOptions::new(CompileLimits::STANDARD)).unwrap();
    let dispatched: Vec<_> = prog
        .planned()
        .filter(|(_, p)| !p.dispatches().is_empty())
        .collect();
    assert_eq!(
        dispatched.len(),
        1,
        "paged 3-arm block must fuse into 1 dispatch"
    );
    assert_eq!(
        prog.state_commit().inplace.get(&k_out.id()),
        Some(&k_pool.id())
    );
    assert_eq!(
        prog.state_commit().inplace.get(&v_out.id()),
        Some(&v_pool.id())
    );

    for slot in [3i32, -1i32] {
        let (cos_d, sin_d) = make_cos_sin(rot, 55);
        let inputs = HashMap::from([
            (
                q_in.id(),
                Value::Host(HostTensor::f32(vec![1, hq, 1, d], det_f32(hq * d, 1))),
            ),
            (
                k_in.id(),
                Value::Host(HostTensor::f32(vec![1, hkv, 1, d], det_f32(hkv * d, 2))),
            ),
            (
                v_in.id(),
                Value::Host(HostTensor::f32(vec![1, hkv, 1, d], det_f32(hkv * d, 3))),
            ),
            (
                qw.id(),
                Value::Host(HostTensor::f32(vec![d], det_f32(d, 4))),
            ),
            (
                kw.id(),
                Value::Host(HostTensor::f32(vec![d], det_f32(d, 5))),
            ),
            (
                cos.id(),
                Value::Host(HostTensor::f32(vec![1, 1, 1, rot], cos_d)),
            ),
            (
                sin.id(),
                Value::Host(HostTensor::f32(vec![1, 1, 1, rot], sin_d)),
            ),
            (
                write_slots.id(),
                Value::Host(HostTensor::i32(vec![1], vec![slot])),
            ),
            (
                k_pool.id(),
                Value::Host(HostTensor::f32(
                    vec![pool, hkv, d],
                    det_f32(pool * hkv * d, 6),
                )),
            ),
            (
                v_pool.id(),
                Value::Host(HostTensor::f32(
                    vec![pool, hkv, d],
                    det_f32(pool * hkv * d, 7),
                )),
            ),
        ]);
        let r_ref = eval(&g, &inputs, EvalOptions::default()).unwrap();
        let r_opt = eval(prog.graph(), &inputs, EvalOptions::default()).unwrap();
        assert_eq!(
            value_bits(&r_opt.output),
            value_bits(&r_ref.output),
            "slot={slot} q"
        );
        assert_eq!(
            value_bits(&r_opt.state[0]),
            value_bits(&r_ref.state[0]),
            "slot={slot} k_pool"
        );
        assert_eq!(
            value_bits(&r_opt.state[1]),
            value_bits(&r_ref.state[1]),
            "slot={slot} v_pool"
        );
    }
}

#[test]
fn out_of_range_dynamic_update_starts_preserve_oracle_index_faults() {
    let cfg = ContiguousCfg {
        hq: 4,
        hkv: 2,
        d: 64,
        rot: 64,
        max_seq: 9,
        kv_dtype: DType::F32,
        with_norm: true,
        explicit_cast: false,
        order_vkq: false,
    };
    let f = build_contiguous_block(cfg);
    let rocm = Target::Gpu {
        backend: Backend::AmdGcn(AmdArch::gfx1151()),
        caps: default_caps_for(Backend::AmdGcn(AmdArch::gfx1151())),
    };
    let prog = compile(
        &f.graph,
        &rocm,
        &CompileOptions::new(CompileLimits::STANDARD),
    )
    .unwrap();
    for (bad_pos, expected_kind) in [
        (-3i32, IndexFaultKind::Negative),
        (19i32, IndexFaultKind::OutOfRange),
    ] {
        let ref_err = eval_contiguous(&f.graph, &f, cfg, &[bad_pos])
            .expect_err("unfused faults on bad index");
        let opt_err = eval_contiguous(prog.graph(), &f, cfg, &[bad_pos])
            .expect_err("compiled faults on bad index");
        match (ref_err, opt_err) {
            (EvalError::Index(a), EvalError::Index(b)) => {
                assert_eq!(a.kind, expected_kind);
                assert_eq!(b.kind, expected_kind);
            }
            other => panic!("expected Index({expected_kind:?}), got {other:?}"),
        }
    }
}

#[test]
fn near_miss_prefill_t2_is_not_fused_into_row_state_sink() {
    let b = Builder::for_tests();
    let k_in = b
        .slot(Slot::Activation, TensorType::f32(vec![1, 2, 2, 64]))
        .unwrap();
    let cos = b
        .slot(Slot::Activation, TensorType::f32(vec![1, 1, 2, 64]))
        .unwrap();
    let sin = b
        .slot(Slot::Activation, TensorType::f32(vec![1, 1, 2, 64]))
        .unwrap();
    let pos = b
        .slot_named(Slot::Pos, "pos", TensorType::new(vec![], DType::I32))
        .unwrap();
    let k_state = b
        .state_input(
            "kv.l0.k",
            TensorType::f32(vec![1, 2, 17, 64]),
            StateRole::Positional { axis: 2 },
        )
        .unwrap();
    let k_out = {
        let _layer = b.layer_scope(0);
        let kr = ops::rope_partial(&b, k_in, cos, sin, 64, 64, 3).unwrap();
        b.dynamic_update_slice_dyn(k_state, kr, pos, 2).unwrap()
    };
    let g = b
        .finish(Outputs::new(k_out).with_state(&[(k_state, k_out)]))
        .unwrap();
    let rocm = Target::Gpu {
        backend: Backend::AmdGcn(AmdArch::gfx1151()),
        caps: default_caps_for(Backend::AmdGcn(AmdArch::gfx1151())),
    };
    let prog = compile(&g, &rocm, &CompileOptions::new(CompileLimits::STANDARD)).unwrap();
    assert!(
        prog.graph()
            .eqns()
            .iter()
            .any(|e| matches!(e.op, OpKind::DynamicUpdateSlice { .. })),
        "T=2 DynamicUpdateSlice must NOT be absorbed into FusedRow"
    );
    assert!(
        !prog
            .graph()
            .eqns()
            .iter()
            .any(|e| matches!(&e.op, OpKind::FusedRow(r) if r.output_sink_base().is_some())),
        "no RowStep::WriteSlice should exist for T=2"
    );
}

#[test]
fn near_miss_live_base_after_update_is_not_fused_into_row_state_sink() {
    let b = Builder::for_tests();
    let k_in = b
        .slot(Slot::Activation, TensorType::f32(vec![1, 2, 1, 64]))
        .unwrap();
    let cos = b
        .slot(Slot::Activation, TensorType::f32(vec![1, 1, 1, 64]))
        .unwrap();
    let sin = b
        .slot(Slot::Activation, TensorType::f32(vec![1, 1, 1, 64]))
        .unwrap();
    let pos = b
        .slot_named(Slot::Pos, "pos", TensorType::new(vec![], DType::I32))
        .unwrap();
    let k_state = b
        .state_input(
            "kv.l0.k",
            TensorType::f32(vec![1, 2, 17, 64]),
            StateRole::Positional { axis: 2 },
        )
        .unwrap();
    let (out, k_out) = {
        let _layer = b.layer_scope(0);
        let kr = ops::rope_partial(&b, k_in, cos, sin, 64, 64, 3).unwrap();
        let ko = b.dynamic_update_slice_dyn(k_state, kr, pos, 2).unwrap();
        // Reads `k_state` AFTER the update, preventing in-place donation.
        let old = b
            .binary_scalar(ElementwiseBinOp::Mul, k_state, Scalar::F32(2.0))
            .unwrap();
        let sum = b.binary(ElementwiseBinOp::Add, ko, old).unwrap();
        (sum, ko)
    };
    let g = b
        .finish(Outputs::new(out).with_state(&[(k_state, k_out)]))
        .unwrap();
    let rocm = Target::Gpu {
        backend: Backend::AmdGcn(AmdArch::gfx1151()),
        caps: default_caps_for(Backend::AmdGcn(AmdArch::gfx1151())),
    };
    let prog = compile(&g, &rocm, &CompileOptions::new(CompileLimits::STANDARD)).unwrap();
    assert!(
        prog.graph()
            .eqns()
            .iter()
            .any(|e| matches!(e.op, OpKind::DynamicUpdateSlice { .. })),
        "update whose base is still read later must NOT fuse into RowStateSink"
    );
    assert!(prog.state_commit().inplace.is_empty());
}

#[test]
fn near_miss_over_256_total_rows_is_not_horizontally_grouped() {
    // Hq=200 + Hkv=100 = 300 > 256 -> Q and K must not merge horizontally into one FusedRow.
    let f = build_contiguous_block(ContiguousCfg {
        hq: 200,
        hkv: 100,
        d: 64,
        rot: 64,
        max_seq: 16,
        kv_dtype: DType::F32,
        with_norm: true,
        explicit_cast: false,
        order_vkq: false,
    });
    let rocm = Target::Gpu {
        backend: Backend::AmdGcn(AmdArch::gfx1151()),
        caps: default_caps_for(Backend::AmdGcn(AmdArch::gfx1151())),
    };
    let prog = compile(
        &f.graph,
        &rocm,
        &CompileOptions::new(CompileLimits::STANDARD),
    )
    .unwrap();
    let side_outputs = prog
        .graph()
        .eqns()
        .iter()
        .filter(|e| matches!(e.op, OpKind::SideOutput { .. }))
        .count();
    // Q (200 rows) cannot group with K (100 rows); K (100) + V (100) = 200 <= 256 CAN group (1 side output),
    // so there are at least 2 dispatches (never 1 single 3-arm dispatch of 400 rows).
    let dispatched = prog
        .planned()
        .filter(|(_, p)| !p.dispatches().is_empty())
        .count();
    assert!(
        dispatched >= 2 && side_outputs <= 1,
        "total_rows=400 must not merge all 3 arms into 1 dispatch (dispatched={dispatched}, side_outputs={side_outputs})"
    );
}

#[test]
fn undonatable_fused_row_sink_is_refused_with_scatter_not_in_place() {
    // Directly construct a graph whose FusedRow carries a RowStep::WriteSlice over a non-state input.
    let b = Builder::for_tests();
    let base = b
        .slot(Slot::Activation, TensorType::f32(vec![1, 2, 8, 64]))
        .unwrap();
    let upd = b
        .slot(Slot::Activation, TensorType::f32(vec![1, 2, 1, 64]))
        .unwrap();
    let pos = b
        .slot_named(Slot::Pos, "pos", TensorType::new(vec![], DType::I32))
        .unwrap();
    let mut plan = b.append_plan(0).unwrap();
    let region = poot_graph_ir::RowRegion {
        n_inputs: 3,
        axis: 3,
        steps: vec![RowStep::WriteSlice {
            base: poot_graph_ir::LocalId::new(0),
            update: poot_graph_ir::LocalId::new(1),
            index: poot_graph_ir::FusedOperand::Local(poot_graph_ir::LocalId::new(2)),
            axis: 2,
        }],
        output: poot_graph_ir::LocalId::new(3),
        side_outputs: Vec::new(),
    };
    let out = plan
        .equation(
            OpKind::FusedRow(region),
            vec![
                Atom::Value(base.id()),
                Atom::Value(upd.id()),
                Atom::Value(pos.id()),
            ],
        )
        .unwrap();
    plan.declare_result(out).unwrap();
    let mut prep = b.preflight_append(plan).unwrap();
    let out = b.commit_append(&mut prep).unwrap();
    let g = b.finish(out).unwrap();
    let rocm = Target::Gpu {
        backend: Backend::AmdGcn(AmdArch::gfx1151()),
        caps: default_caps_for(Backend::AmdGcn(AmdArch::gfx1151())),
    };
    let err = compile(&g, &rocm, &CompileOptions::new(CompileLimits::STANDARD))
        .expect_err("non-state FusedRow sink must be refused");
    assert!(
        matches!(
            err,
            poot_graph_plan::CompileError::Plan(ref plan_err)
                if matches!(**plan_err, PlanError::ScatterNotInPlace { value } if value == out.id())
        ),
        "expected ScatterNotInPlace, got {err:?}"
    );
}
