//! Planner, oracle, KIR-interpreter, and all-backend codegen tests for:
//! - Workgroup-parallel standalone `ArgTopK` (`E = 16, 256, 600`, ties, missing ranks, NaNs)
//! - `StableRank` fused top-`k` `SideOutput(0)` (unmasked and masked, ties, NaNs, `-0.0`)
//! - Narrow `BF16` / `F16` `Attention` sinks (Streaming, SplitKv, and Tiled schedules)
//! - Streaming `Scan` (`DeltaRule` and `Kda`) GQA (`Grouped` and `Tiled`) repeat folding and
//!   `SplitY` `SideOutput(0)` state publication.

use std::collections::HashMap;

use poot_codegen::compile_kernel;
use poot_eval::{EvalOptions, Value, eval};
use poot_graph_ir::{
    Atom, Builder, ElementwiseBinOp, Graph, MatmulPrecision, OpKind, Outputs, ScanAttrs,
    ScanFamily, ScanOutput, ScanQkRepeat, Slot, StateRole, TensorType, ValueId, ops,
};
use poot_graph_plan::{
    CompileLimits, CompileOptions, KernelChoice, Plan, Program, Target, compile,
};
use poot_kernel_ir::Ty;
use poot_kernel_ir::interp::{Buffer, run};
use poot_kernelgen::{AttentionSink, DeltaChunkStage, KernelRequest, KvLane};
use poot_target::{AmdArch, Backend};
use poot_tensor::float::{f32_to_bf16, f32_to_f16};
use poot_tensor::{DType, HostTensor};
use poot_test_util::assert_close_scaled;
use poot_test_util::device_caps::{
    default_caps_for, ptx_sm120, vulkan_rdna3_igpu, wgpu_rdna3_igpu,
};

fn gpu_targets() -> [(&'static str, Target); 4] {
    [
        (
            "rocm",
            Target::Gpu {
                backend: Backend::AmdGcn(AmdArch::gfx1151()),
                caps: default_caps_for(Backend::AmdGcn(AmdArch::gfx1151())),
            },
        ),
        (
            "vulkan",
            Target::Gpu {
                backend: Backend::SpirvVulkan,
                caps: vulkan_rdna3_igpu(),
            },
        ),
        (
            "nvptx",
            Target::Gpu {
                backend: Backend::Nvptx,
                caps: ptx_sm120(),
            },
        ),
        (
            "wgpu",
            Target::Gpu {
                backend: Backend::SpirvVulkan,
                caps: wgpu_rdna3_igpu(),
            },
        ),
    ]
}

fn compile_with(g: &Graph, target: &Target, precision: MatmulPrecision) -> Program {
    compile(
        g,
        target,
        &CompileOptions::new(CompileLimits::STANDARD).with_matmul_precision(precision),
    )
    .expect("program compiles")
}

fn dispatch_count(program: &Program) -> usize {
    program
        .plans()
        .iter()
        .map(|plan| match plan {
            Plan::Dispatches(dispatches) => dispatches.len(),
            Plan::Alias(_) | Plan::View { .. } | Plan::SideOutput { .. } | Plan::Graph => 0,
        })
        .sum()
}

fn pseudo_f32s(count: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (((state >> 40) % 1024) as f32 / 512.0 - 1.0) * scale
        })
        .collect()
}

fn pack_bf16_u32s(values: &[f32]) -> Vec<u32> {
    let mut words = vec![0u32; values.len().div_ceil(2)];
    for (i, &v) in values.iter().enumerate() {
        let bits = u32::from(f32_to_bf16(v));
        words[i / 2] |= bits << ((i % 2) * 16);
    }
    words
}

fn build_router_graph(
    rows: usize,
    experts: usize,
    k: usize,
    masked: bool,
) -> (Graph, ValueId, Option<ValueId>) {
    let b = Builder::for_tests();
    let scores = b
        .slot_named(
            Slot::Activation,
            "scores",
            TensorType::f32(vec![rows, experts]),
        )
        .unwrap();
    let eligible = masked.then(|| {
        b.slot_named(
            Slot::Activation,
            "eligible",
            TensorType::f32(vec![rows, experts]),
        )
        .unwrap()
    });
    let rank = match eligible {
        Some(elig) => ops::stable_descending_rank_masked(&b, scores, elig).unwrap(),
        None => ops::stable_descending_rank(&b, scores).unwrap(),
    };
    let top_k = b.arg_top_k(rank, k).unwrap();
    // Keep both `rank` (as router mask consumer) and `top_k` (as output) live.
    let top_k_f32 = b.cast(top_k, DType::F32).unwrap();
    let sum_rank = b.reduce(poot_graph_ir::RedOp::Sum, rank, 1, true).unwrap();
    let out = b
        .binary(ElementwiseBinOp::Add, top_k_f32, sum_rank)
        .unwrap();
    let g = b.finish(Outputs::new(out)).unwrap();
    (g, scores.id(), eligible.map(|e| e.id()))
}

#[test]
fn stable_rank_arg_top_k_fuses_to_side_output_and_matches_eval_bit_exact() {
    let (rows, experts, k) = (2, 256, 8);
    for masked in [false, true] {
        let (traced, scores_id, elig_id) = build_router_graph(rows, experts, k, masked);
        let mut score_vals = pseudo_f32s(rows * experts, 11 + u64::from(masked), 3.0);
        // Inject ties, -0.0, +0.0, and NaN to test exact canonical ordering.
        score_vals[3] = 2.5;
        score_vals[19] = 2.5;
        score_vals[42] = -0.0;
        score_vals[43] = 0.0;
        score_vals[77] = f32::NAN;
        score_vals[experts + 5] = 1.25;
        score_vals[experts + 100] = 1.25;

        let mut inputs = HashMap::new();
        inputs.insert(
            scores_id,
            Value::from(HostTensor::f32(vec![rows, experts], score_vals.clone())),
        );
        let elig_vals = elig_id.map(|id| {
            let vals: Vec<f32> = (0..rows * experts)
                .map(|i| if i % 3 == 0 { 0.0 } else { 1.0 })
                .collect();
            inputs.insert(
                id,
                Value::from(HostTensor::f32(vec![rows, experts], vals.clone())),
            );
            vals
        });

        let ref_eval =
            eval(&traced, &inputs, EvalOptions::default().keep_environment()).expect("traced eval");
        let ref_out = ref_eval
            .output
            .into_host()
            .unwrap()
            .as_f32()
            .unwrap()
            .to_vec();

        for (label, target) in gpu_targets() {
            let program = compile_with(&traced, &target, MatmulPrecision::Exact);
            let g = program.graph();
            assert!(
                !g.eqns()
                    .iter()
                    .any(|e| matches!(e.op, OpKind::ArgTopK { .. })),
                "{label} masked={masked}: ArgTopK dispatch must be eliminated"
            );
            let (sr_eqn, sr_plan) = program
                .planned()
                .find(|(e, _)| matches!(e.op, OpKind::StableRank(_)))
                .expect("compiled graph keeps StableRank");
            assert!(
                matches!(sr_eqn.op, OpKind::StableRank(a) if a.masked == masked && a.top_k == Some(k)),
                "{label}: StableRank must carry top_k=Some({k}), got {:?}",
                sr_eqn.op
            );
            let side_eqn = g
                .eqns()
                .iter()
                .find(|e| {
                    matches!(e.op, OpKind::SideOutput { index: 0, .. })
                        && e.inputs == [Atom::Value(sr_eqn.out)]
                })
                .expect("SideOutput(0) paired with StableRank");

            // Tier-1 bit-exact oracle check on compiled graph.
            let comp_eval =
                eval(g, &inputs, EvalOptions::default().keep_environment()).expect("compiled eval");
            let comp_out = comp_eval
                .output
                .into_host()
                .unwrap()
                .as_f32()
                .unwrap()
                .to_vec();
            let ref_bits: Vec<u32> = ref_out.iter().map(|v| v.to_bits()).collect();
            let comp_bits: Vec<u32> = comp_out.iter().map(|v| v.to_bits()).collect();
            assert_eq!(
                ref_bits, comp_bits,
                "{label} masked={masked}: compiled eval bit-exact"
            );

            // Execute the generated StableRank KIR body through the interpreter and check both
            // `rank` and `top_k` (`SideOutput(0)`) bit-for-bit!
            let env = comp_eval.environment.unwrap();
            let expected_rank = env[sr_eqn.out]
                .as_ref()
                .unwrap()
                .as_host()
                .unwrap()
                .as_f32()
                .unwrap()
                .to_vec();
            let expected_topk = env[side_eqn.out]
                .as_ref()
                .unwrap()
                .as_host()
                .unwrap()
                .as_i32()
                .unwrap()
                .to_vec();

            let dispatch = sr_plan.single().expect("single StableRank dispatch");
            let body = dispatch.body();
            let launch = dispatch.launch();
            let mut bufs = vec![Buffer::from_f32s(&score_vals)];
            if let Some(ref ev) = elig_vals {
                bufs.push(Buffer::from_f32s(ev));
            }
            // Side write 0 (`top_k`) comes before primary output (`rank`).
            let topk_buf_idx = bufs.len();
            bufs.push(Buffer::from_i32s(&vec![-999i32; rows * k]));
            let rank_buf_idx = bufs.len();
            bufs.push(Buffer::from_f32s(&vec![f32::NAN; rows * experts]));
            let wg = body.workgroup_size;
            let groups = [
                launch.grid[0].div_ceil(wg[0]),
                launch.grid[1].div_ceil(wg[1]),
                1,
            ];
            run(body, groups, &mut bufs).expect("StableRank KIR interp");
            assert_eq!(
                bufs[topk_buf_idx].to_i32s().unwrap(),
                expected_topk,
                "{label} masked={masked}: StableRank SideOutput(0) top_k bit-exact"
            );
            let got_rank_bits: Vec<u32> = bufs[rank_buf_idx]
                .to_f32s()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect();
            let exp_rank_bits: Vec<u32> = expected_rank.iter().map(|v| v.to_bits()).collect();
            assert_eq!(
                got_rank_bits, exp_rank_bits,
                "{label} masked={masked}: StableRank primary output rank bit-exact"
            );
        }
    }
}

#[test]
fn standalone_workgroup_parallel_arg_top_k_matches_eval_across_extents_and_ties() {
    let target = gpu_targets()[0].1;
    for (rows, e, k) in [(2, 16, 4), (3, 256, 8), (2, 600, 8), (1, 16, 1)] {
        let b = Builder::for_tests();
        let rank = b
            .slot_named(Slot::Activation, "rank", TensorType::f32(vec![rows, e]))
            .unwrap();
        let top_k = b.arg_top_k(rank, k).unwrap();
        let g = b.finish(top_k).unwrap();

        let program = compile_with(&g, &target, MatmulPrecision::Exact);
        let (eqn, plan) = program
            .planned()
            .find(|(eq, _)| matches!(eq.op, OpKind::ArgTopK { .. }))
            .expect("standalone ArgTopK kept");
        assert!(matches!(eqn.op, OpKind::ArgTopK { k: kk } if kk == k));
        let dispatch = plan.single().expect("single ArgTopK dispatch");
        let body = dispatch.body();
        let launch = dispatch.launch();
        let wg = body.workgroup_size;
        let groups = [
            launch.grid[0].div_ceil(wg[0]),
            launch.grid[1].div_ceil(wg[1]),
            1,
        ];
        assert_eq!(
            groups[0] * groups[1],
            rows as u32,
            "ArgTopK launches 1 workgroup per row"
        );

        // 1. Valid permutation input -> compare with poot_eval bit-for-bit.
        let mut perm_ranks = Vec::with_capacity(rows * e);
        for r in 0..rows {
            for j in 0..e {
                let rank_val = ((j * 37 + r * 13 + 7) % e) as f32;
                perm_ranks.push(rank_val);
            }
        }
        let mut inputs = HashMap::new();
        inputs.insert(
            rank.id(),
            Value::from(HostTensor::f32(vec![rows, e], perm_ranks.clone())),
        );
        let expected = eval(&g, &inputs, EvalOptions::default())
            .expect("eval permutation")
            .output
            .into_host()
            .unwrap()
            .as_i32()
            .unwrap()
            .to_vec();

        let mut bufs = vec![
            Buffer::from_f32s(&perm_ranks),
            Buffer::from_i32s(&vec![-1i32; rows * k]),
        ];
        run(body, groups, &mut bufs).expect("ArgTopK interp permutation");
        assert_eq!(
            bufs[1].to_i32s().unwrap(),
            expected,
            "rows={rows} e={e} k={k}: permutation parity"
        );

        // 2. Duplicate ranks (last-wins), missing rank (0), and NaN (ignored).
        let mut dup_ranks = vec![(e - 1) as f32; rows * e];
        for r in 0..rows {
            dup_ranks[r * e + 2] = 0.0;
            dup_ranks[r * e + e - 3] = 0.0; // duplicate rank 0 -> last-wins must pick e - 3
            if k > 1 {
                dup_ranks[r * e + 1] = f32::NAN; // NaN must be ignored
                // rank 1 intentionally missing -> must yield 0
            }
        }
        let mut ref_dup = vec![0i32; rows * k];
        for r in 0..rows {
            for j in 0..e {
                let v = dup_ranks[r * e + j];
                for t in 0..k {
                    if v == (t as f32) {
                        ref_dup[r * k + t] = j as i32;
                    }
                }
            }
        }
        let mut bufs_dup = vec![
            Buffer::from_f32s(&dup_ranks),
            Buffer::from_i32s(&vec![-1i32; rows * k]),
        ];
        run(body, groups, &mut bufs_dup).expect("ArgTopK interp duplicates");
        assert_eq!(
            bufs_dup[1].to_i32s().unwrap(),
            ref_dup,
            "rows={rows} e={e} k={k}: duplicate last-wins and missing=0 parity"
        );
    }
}

#[derive(Clone, Copy)]
struct SinkAttnDims {
    batch: usize,
    hq: usize,
    n_rep: usize,
    lq: usize,
    lk: usize,
    dk: usize,
}

fn build_narrow_sink_attention(
    dims: SinkAttnDims,
    sink_dtype: DType,
    sink_is_const: bool,
) -> (Graph, Vec<ValueId>, ValueId) {
    let SinkAttnDims {
        batch,
        hq,
        n_rep,
        lq,
        lk,
        dk,
    } = dims;
    let b = Builder::for_tests();
    let hkv = hq / n_rep;
    let q = b
        .slot_named(
            Slot::Activation,
            "q",
            TensorType::f32(vec![batch, hq, lq, dk]),
        )
        .unwrap();
    let k = b
        .slot_named(
            Slot::Activation,
            "k",
            TensorType::f32(vec![batch, hkv, lk, dk]),
        )
        .unwrap();
    let v = b
        .slot_named(
            Slot::Activation,
            "v",
            TensorType::f32(vec![batch, hkv, lk, dk]),
        )
        .unwrap();
    let mask = b
        .slot_named(
            Slot::Activation,
            "mask",
            TensorType::f32(vec![batch, 1, lq, lk]),
        )
        .unwrap();
    let raw_sinks = if sink_is_const {
        b.constant("sinks", TensorType::new(vec![hq], sink_dtype))
            .unwrap()
    } else {
        let f32_slot = b
            .slot_named(Slot::Activation, "sinks_in", TensorType::f32(vec![hq]))
            .unwrap();
        if sink_dtype == DType::F32 {
            f32_slot
        } else {
            b.cast(f32_slot, sink_dtype).unwrap()
        }
    };
    let sinks_f32 = if sink_dtype == DType::F32 {
        raw_sinks
    } else {
        b.cast(raw_sinks, DType::F32).unwrap()
    };
    let out = ops::masked_attention(
        &b,
        ops::MaskedAttention {
            q,
            keys: ops::AttentionKeys::Single(k),
            v,
            mask,
            n_rep,
            scale: 1.0 / (dk as f32).sqrt(),
            attn_logit_softcap: None,
            sinks: Some(sinks_f32),
        },
    )
    .unwrap();
    let g = b.finish(out).unwrap();
    let sink_input = if sink_is_const {
        raw_sinks.id()
    } else {
        g.inputs()[4]
    };
    (g, vec![q.id(), k.id(), v.id(), mask.id()], sink_input)
}

#[test]
fn narrow_bf16_and_f16_attention_sinks_eliminate_cast_and_match_eval() {
    // 1. Decode (Streaming / SplitKv) AND Prefill (Tiled) with BF16 and F16 const sinks.
    for (case_label, lq, lk, dk, sink_dtype) in [
        ("decode_bf16_const", 1, 16, 16, DType::BF16),
        ("decode_f16_const", 1, 16, 16, DType::F16),
        ("prefill_tiled_bf16_const", 64, 64, 32, DType::BF16),
        ("prefill_tiled_f16_const", 64, 64, 32, DType::F16),
    ] {
        let (batch, hq, n_rep) = (1, 8, 2);
        let hkv = hq / n_rep;
        let (traced, slot_ids, sink_id) = build_narrow_sink_attention(
            SinkAttnDims {
                batch,
                hq,
                n_rep,
                lq,
                lk,
                dk,
            },
            sink_dtype,
            true,
        );

        let q_vals = pseudo_f32s(batch * hq * lq * dk, 101, 0.5);
        let k_vals = pseudo_f32s(batch * hkv * lk * dk, 102, 0.5);
        let v_vals = pseudo_f32s(batch * hkv * lk * dk, 103, 0.5);
        let mask_vals = vec![0.0f32; batch * lq * lk];
        let sink_f32s = pseudo_f32s(hq, 104, 1.5);
        let sink_tensor = match sink_dtype {
            DType::BF16 => HostTensor::bf16(
                vec![hq],
                sink_f32s.iter().map(|&v| f32_to_bf16(v)).collect(),
            ),
            DType::F16 => {
                HostTensor::f16(vec![hq], sink_f32s.iter().map(|&v| f32_to_f16(v)).collect())
            }
            _ => unreachable!(),
        };

        let mut inputs = HashMap::new();
        inputs.insert(
            slot_ids[0],
            Value::from(HostTensor::f32(vec![batch, hq, lq, dk], q_vals.clone())),
        );
        inputs.insert(
            slot_ids[1],
            Value::from(HostTensor::f32(vec![batch, hkv, lk, dk], k_vals.clone())),
        );
        inputs.insert(
            slot_ids[2],
            Value::from(HostTensor::f32(vec![batch, hkv, lk, dk], v_vals.clone())),
        );
        inputs.insert(
            slot_ids[3],
            Value::from(HostTensor::f32(vec![batch, 1, lq, lk], mask_vals.clone())),
        );
        inputs.insert(sink_id, Value::from(sink_tensor));

        let ref_out = eval(&traced, &inputs, EvalOptions::default())
            .expect("traced attention eval")
            .output
            .into_host()
            .unwrap()
            .as_f32()
            .unwrap()
            .to_vec();

        for (target_label, target) in gpu_targets() {
            let program = compile_with(&traced, &target, MatmulPrecision::Exact);
            let g = program.graph();
            assert!(
                !g.eqns().iter().any(|e| matches!(e.op, OpKind::Cast { .. })),
                "{case_label} on {target_label}: Cast(sinks) dispatch must be eliminated"
            );
            let (attn_eqn, attn_plan) = program
                .planned()
                .find(|(e, _)| matches!(e.op, OpKind::Attention(_)))
                .expect("Attention op present");
            let expected_sink = match sink_dtype {
                DType::BF16 => AttentionSink::PerHeadBf16Packed,
                DType::F16 => AttentionSink::PerHead(KvLane::F16),
                _ => unreachable!(),
            };
            match program.kernel_choice(attn_eqn) {
                KernelChoice::Generated(KernelRequest::Attention(spec)) => {
                    assert_eq!(spec.sink, expected_sink, "{case_label} on {target_label}");
                }
                KernelChoice::Generated(KernelRequest::AttentionRows(rows)) => {
                    assert_eq!(
                        rows.spec.sink, expected_sink,
                        "{case_label} on {target_label}"
                    );
                }
                other => panic!("unexpected choice: {other:?}"),
            }

            // Tier-1 bit-exact oracle match on compiled graph.
            let comp_out = eval(g, &inputs, EvalOptions::default())
                .expect("compiled attention eval")
                .output
                .into_host()
                .unwrap()
                .as_f32()
                .unwrap()
                .to_vec();
            let ref_bits: Vec<u32> = ref_out.iter().map(|v| v.to_bits()).collect();
            let comp_bits: Vec<u32> = comp_out.iter().map(|v| v.to_bits()).collect();
            assert_eq!(
                ref_bits, comp_bits,
                "{case_label} on {target_label}: eval bit-exact"
            );

            // KIR interpreter parity on single-dispatch decode & tiled bodies (where no WMMA).
            if target_label == "vulkan"
                && lq == 1
                && let Some(dispatch) = attn_plan.single()
            {
                let body = dispatch.body();
                let launch = dispatch.launch();
                let sink_buf = match sink_dtype {
                    DType::BF16 => Buffer::from_u32s(&pack_bf16_u32s(&sink_f32s)),
                    DType::F16 => Buffer::from_halves(Ty::F16, &sink_f32s),
                    _ => unreachable!(),
                };
                let mut bufs = vec![
                    Buffer::from_f32s(&q_vals),
                    Buffer::from_f32s(&k_vals),
                    Buffer::from_f32s(&v_vals),
                    Buffer::from_f32s(&mask_vals),
                    sink_buf,
                    Buffer::from_f32s(&vec![f32::NAN; batch * hq * lq * dk]),
                ];
                let wg = body.workgroup_size;
                let groups = [
                    launch.grid[0].div_ceil(wg[0]),
                    launch.grid[1].div_ceil(wg[1]),
                    1,
                ];
                run(body, groups, &mut bufs).expect("Attention KIR interp");
                assert_close_scaled(&bufs[5].to_f32s().unwrap(), &ref_out, 1e-4, case_label);
            }
        }
    }

    // 2. Non-const BF16 sinks on native two-byte float targets (ROCm/PTX) fold to native
    //    `AttentionSink::PerHead(KvLane::Bf16)` and eliminate the widening cast.
    let (non_const_g, _, _) = build_narrow_sink_attention(
        SinkAttnDims {
            batch: 1,
            hq: 4,
            n_rep: 2,
            lq: 1,
            lk: 8,
            dk: 16,
        },
        DType::BF16,
        false,
    );
    for (target_label, target) in gpu_targets() {
        let native_bf16 = matches!(target, Target::Gpu { caps, .. } if caps.two_byte_floats.bf16);
        if !native_bf16 {
            continue;
        }
        let program = compile_with(&non_const_g, &target, MatmulPrecision::Exact);
        let (attn_eqn, _) = program
            .planned()
            .find(|(e, _)| matches!(e.op, OpKind::Attention(_)))
            .unwrap_or_else(|| panic!("{target_label}: OpKind::Attention must survive"));
        let sink_spec = match program.kernel_choice(attn_eqn) {
            KernelChoice::Generated(KernelRequest::Attention(spec)) => spec.sink,
            KernelChoice::Generated(KernelRequest::AttentionRows(rows)) => rows.spec.sink,
            other => panic!("unexpected choice: {other:?}"),
        };
        assert_eq!(
            sink_spec,
            AttentionSink::PerHead(KvLane::Bf16),
            "{target_label}: native two-byte target folds non-const BF16 sink"
        );
    }
}

fn build_gqa_scan_graph(
    family: ScanFamily,
    h_qk: usize,
    n_rep: usize,
    len: usize,
    width: usize,
    tiled: bool,
) -> (Graph, [ValueId; 6]) {
    let b = Builder::for_tests();
    let h = h_qk * n_rep;
    let q_in = b
        .slot_named(
            Slot::Activation,
            "q",
            TensorType::f32(vec![1, h_qk, len, width]),
        )
        .unwrap();
    let k_in = b
        .slot_named(
            Slot::Activation,
            "k",
            TensorType::f32(vec![1, h_qk, len, width]),
        )
        .unwrap();
    let v_in = b
        .slot_named(
            Slot::Activation,
            "v",
            TensorType::f32(vec![1, h, len, width]),
        )
        .unwrap();
    let g_shape = match family {
        ScanFamily::DeltaRule => vec![1, h, len, 1],
        ScanFamily::Kda => vec![1, h, len, width],
        ScanFamily::Ssd => unreachable!(),
    };
    let g_in = b
        .slot_named(Slot::Activation, "g", TensorType::f32(g_shape))
        .unwrap();
    let beta_in = b
        .slot_named(
            Slot::Activation,
            "beta",
            TensorType::f32(vec![1, h, len, 1]),
        )
        .unwrap();
    let s_in = b
        .state_input(
            "s_in",
            TensorType::f32(vec![1, h, width, width]),
            StateRole::Recurrent,
        )
        .unwrap();

    let expand = |x| {
        if tiled {
            ops::repeat_kv_tiled(&b, x, n_rep).unwrap()
        } else {
            ops::repeat_kv(&b, x, n_rep).unwrap()
        }
    };
    let q_exp = expand(q_in);
    let k_exp = expand(k_in);
    let res = b
        .scan(
            ScanAttrs::new(family, len.next_power_of_two()),
            &[q_exp, k_exp, v_in, g_in, beta_in, s_in],
        )
        .unwrap();
    let g = b
        .finish(Outputs::new(res.y).with_state(&[(s_in, res.s_out)]))
        .unwrap();
    (
        g,
        [
            q_in.id(),
            k_in.id(),
            v_in.id(),
            g_in.id(),
            beta_in.id(),
            s_in.id(),
        ],
    )
}

#[test]
fn streaming_scan_gqa_grouped_and_tiled_split_state_eliminates_broadcast_and_slice() {
    let cases = [
        (
            "delta_grouped_small",
            ScanFamily::DeltaRule,
            4,
            2,
            1,
            16,
            false,
        ),
        (
            "delta_tiled_small",
            ScanFamily::DeltaRule,
            4,
            2,
            1,
            16,
            true,
        ),
        ("kda_grouped_small", ScanFamily::Kda, 4, 2, 1, 16, false),
        ("kda_tiled_small", ScanFamily::Kda, 4, 2, 1, 16, true),
        (
            "delta_tiled_qwen4_dims",
            ScanFamily::DeltaRule,
            16,
            2,
            1,
            128,
            true,
        ),
    ];

    for (label, family, h_qk, n_rep, len, width, tiled) in cases {
        let h = h_qk * n_rep;
        let (traced, ids) = build_gqa_scan_graph(family, h_qk, n_rep, len, width, tiled);

        let q_vals = pseudo_f32s(h_qk * len * width, 201, 0.25);
        let k_vals = pseudo_f32s(h_qk * len * width, 202, 0.25);
        let v_vals = pseudo_f32s(h * len * width, 203, 0.5);
        let g_elems = if family == ScanFamily::Kda {
            h * len * width
        } else {
            h * len
        };
        let g_vals: Vec<f32> = pseudo_f32s(g_elems, 204, 0.2)
            .into_iter()
            .map(|x| -x.abs() - 0.05)
            .collect();
        let beta_vals: Vec<f32> = pseudo_f32s(h * len, 205, 0.4)
            .into_iter()
            .map(|x| x.abs() * 0.5 + 0.1)
            .collect();
        let s_vals = pseudo_f32s(h * width * width, 206, 0.25);

        let mut inputs = HashMap::new();
        inputs.insert(
            ids[0],
            Value::from(HostTensor::f32(vec![1, h_qk, len, width], q_vals.clone())),
        );
        inputs.insert(
            ids[1],
            Value::from(HostTensor::f32(vec![1, h_qk, len, width], k_vals.clone())),
        );
        inputs.insert(
            ids[2],
            Value::from(HostTensor::f32(vec![1, h, len, width], v_vals.clone())),
        );
        let g_shape = if family == ScanFamily::Kda {
            vec![1, h, len, width]
        } else {
            vec![1, h, len, 1]
        };
        inputs.insert(
            ids[3],
            Value::from(HostTensor::f32(g_shape, g_vals.clone())),
        );
        inputs.insert(
            ids[4],
            Value::from(HostTensor::f32(vec![1, h, len, 1], beta_vals.clone())),
        );
        inputs.insert(
            ids[5],
            Value::from(HostTensor::f32(vec![1, h, width, width], s_vals.clone())),
        );

        let ref_eval = eval(&traced, &inputs, EvalOptions::default()).expect("traced scan eval");
        let ref_y = ref_eval
            .output
            .into_host()
            .unwrap()
            .as_f32()
            .unwrap()
            .to_vec();
        let ref_s = ref_eval.state[0]
            .as_host()
            .unwrap()
            .as_f32()
            .unwrap()
            .to_vec();

        let expected_rep = if tiled {
            ScanQkRepeat::Tiled(n_rep)
        } else {
            ScanQkRepeat::Grouped(n_rep)
        };

        for (target_label, target) in gpu_targets() {
            let program = compile_with(&traced, &target, MatmulPrecision::Narrow);
            let g = program.graph();
            assert_eq!(
                dispatch_count(&program),
                1,
                "{label} on {target_label}: Broadcast(q), Broadcast(k), and Slice(s_out) must all be eliminated (only 1 Scan dispatch)"
            );
            assert!(
                !g.eqns()
                    .iter()
                    .any(|e| matches!(e.op, OpKind::Broadcast { .. } | OpKind::Slice { .. })),
                "{label} on {target_label}: no Broadcast or Slice equations remain"
            );
            let (scan_eqn, scan_plan) = program
                .planned()
                .find(|(e, _)| matches!(e.op, OpKind::Scan(_)))
                .expect("Scan eqn present");
            assert!(
                matches!(
                    scan_eqn.op,
                    OpKind::Scan(a) if a.qk_repeat == expected_rep && a.output == ScanOutput::SplitY
                ),
                "{label} on {target_label}: got {:?}",
                scan_eqn.op
            );

            // Bit-exact oracle check on compiled graph (skip huge dims on repeated targets).
            if target_label == "rocm" {
                let comp_eval =
                    eval(g, &inputs, EvalOptions::default()).expect("compiled scan eval");
                let comp_y = comp_eval
                    .output
                    .into_host()
                    .unwrap()
                    .as_f32()
                    .unwrap()
                    .to_vec();
                let comp_s = comp_eval.state[0]
                    .as_host()
                    .unwrap()
                    .as_f32()
                    .unwrap()
                    .to_vec();
                assert_eq!(
                    comp_y.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    ref_y.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "{label}: compiled scan y bit-exact"
                );
                assert_eq!(
                    comp_s.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    ref_s.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "{label}: compiled scan s_out bit-exact"
                );

                // Run generated Scan KIR body through interpreter on small dims!
                if width <= 16 {
                    let dispatch = scan_plan.single().expect("single Scan dispatch");
                    let body = dispatch.body();
                    let launch = dispatch.launch();
                    let mut bufs = vec![
                        Buffer::from_f32s(&q_vals),
                        Buffer::from_f32s(&k_vals),
                        Buffer::from_f32s(&v_vals),
                        Buffer::from_f32s(&g_vals),
                        Buffer::from_f32s(&beta_vals),
                        Buffer::from_f32s(&s_vals),
                        // Side write 0 (`s_out`) comes before primary output (`y`).
                        Buffer::from_f32s(&vec![f32::NAN; h * width * width]),
                        Buffer::from_f32s(&vec![f32::NAN; h * len * width]),
                    ];
                    let wg = body.workgroup_size;
                    let groups = [
                        launch.grid[0].div_ceil(wg[0]),
                        launch.grid[1].div_ceil(wg[1]),
                        1,
                    ];
                    run(body, groups, &mut bufs).expect("Scan KIR interp");
                    assert_close_scaled(
                        &bufs[7].to_f32s().unwrap(),
                        &ref_y,
                        1e-4,
                        &format!("{label} y"),
                    );
                    assert_close_scaled(
                        &bufs[6].to_f32s().unwrap(),
                        &ref_s,
                        1e-4,
                        &format!("{label} s_out"),
                    );
                }
            }
        }
    }

    // Near-miss: mismatched q (Grouped) vs k (Tiled) must NOT fold qk_repeat, while split_state still works.
    let b = Builder::for_tests();
    let (h_qk, n_rep, len, width) = (4, 2, 1, 16);
    let h = h_qk * n_rep;
    let q = b
        .slot_named(
            Slot::Activation,
            "q",
            TensorType::f32(vec![1, h_qk, len, width]),
        )
        .unwrap();
    let k = b
        .slot_named(
            Slot::Activation,
            "k",
            TensorType::f32(vec![1, h_qk, len, width]),
        )
        .unwrap();
    let v = b
        .slot_named(
            Slot::Activation,
            "v",
            TensorType::f32(vec![1, h, len, width]),
        )
        .unwrap();
    let g_in = b
        .slot_named(Slot::Activation, "g", TensorType::f32(vec![1, h, len, 1]))
        .unwrap();
    let beta = b
        .slot_named(
            Slot::Activation,
            "beta",
            TensorType::f32(vec![1, h, len, 1]),
        )
        .unwrap();
    let s_in = b
        .state_input(
            "s_in",
            TensorType::f32(vec![1, h, width, width]),
            StateRole::Recurrent,
        )
        .unwrap();
    let q_grouped = ops::repeat_kv(&b, q, n_rep).unwrap();
    let k_tiled = ops::repeat_kv_tiled(&b, k, n_rep).unwrap();
    let res = b
        .scan(
            ScanAttrs::new(ScanFamily::DeltaRule, 1),
            &[q_grouped, k_tiled, v, g_in, beta, s_in],
        )
        .unwrap();
    let near_miss = b
        .finish(Outputs::new(res.y).with_state(&[(s_in, res.s_out)]))
        .unwrap();
    let program = compile_with(&near_miss, &gpu_targets()[0].1, MatmulPrecision::Exact);
    let scan_eqn = program
        .graph()
        .eqns()
        .iter()
        .find(|e| matches!(e.op, OpKind::Scan(_)))
        .expect("Scan present");
    assert!(
        matches!(
            scan_eqn.op,
            OpKind::Scan(a) if a.qk_repeat == ScanQkRepeat::None && a.output == ScanOutput::SplitY
        ),
        "mismatched q/k repeat orders must leave qk_repeat=None, got {:?}",
        scan_eqn.op
    );
}

#[test]
fn all_backend_codegen_compiles_topk_stable_rank_narrow_sink_and_split_scan() {
    let dir = std::env::temp_dir()
        .join("poot-router-scan-attn-codegen")
        .join(format!("pid-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let (router_g, _, _) = build_router_graph(1, 256, 8, true);
    let (topk_g, _) = {
        let b = Builder::for_tests();
        let rank = b
            .slot_named(Slot::Activation, "rank", TensorType::f32(vec![2, 256]))
            .unwrap();
        let out = b.arg_top_k(rank, 8).unwrap();
        (b.finish(out).unwrap(), rank.id())
    };
    let (attn_decode_bf16, _, _) = build_narrow_sink_attention(
        SinkAttnDims {
            batch: 1,
            hq: 8,
            n_rep: 2,
            lq: 1,
            lk: 16,
            dk: 16,
        },
        DType::BF16,
        true,
    );
    let (attn_prefill_bf16, _, _) = build_narrow_sink_attention(
        SinkAttnDims {
            batch: 1,
            hq: 8,
            n_rep: 2,
            lq: 64,
            lk: 64,
            dk: 32,
        },
        DType::BF16,
        true,
    );
    let (scan_tiled_g, _) = build_gqa_scan_graph(ScanFamily::DeltaRule, 16, 2, 1, 128, true);
    let (scan_grouped_g, _) = build_gqa_scan_graph(ScanFamily::Kda, 4, 2, 1, 16, false);
    let (chunked_tiled_d64_g, _) = build_gqa_scan_graph(ScanFamily::DeltaRule, 2, 2, 64, 64, true);
    let (chunked_grouped_d128_g, _) =
        build_gqa_scan_graph(ScanFamily::DeltaRule, 2, 2, 64, 128, false);

    let codegen_targets = [
        (
            "amdgcn",
            Target::Gpu {
                backend: Backend::AmdGcn(AmdArch::gfx1151()),
                caps: default_caps_for(Backend::AmdGcn(AmdArch::gfx1151())),
            },
            Backend::AmdGcn(AmdArch::gfx1151()),
            "hsaco",
        ),
        (
            "spirv",
            Target::Gpu {
                backend: Backend::SpirvVulkan,
                caps: vulkan_rdna3_igpu(),
            },
            Backend::SpirvVulkan,
            "spv",
        ),
        (
            "nvptx",
            Target::Gpu {
                backend: Backend::Nvptx,
                caps: ptx_sm120(),
            },
            Backend::Nvptx,
            "ptx",
        ),
    ];

    for (tag, g, precision) in [
        ("stable_rank_topk", &router_g, MatmulPrecision::Exact),
        ("standalone_topk", &topk_g, MatmulPrecision::Exact),
        (
            "attn_decode_bf16_sink",
            &attn_decode_bf16,
            MatmulPrecision::Exact,
        ),
        (
            "attn_prefill_bf16_sink",
            &attn_prefill_bf16,
            MatmulPrecision::Exact,
        ),
        (
            "scan_tiled_split_state",
            &scan_tiled_g,
            MatmulPrecision::Exact,
        ),
        (
            "scan_grouped_kda_split",
            &scan_grouped_g,
            MatmulPrecision::Exact,
        ),
        (
            "chunked_delta_tiled_d64_split",
            &chunked_tiled_d64_g,
            MatmulPrecision::Narrow,
        ),
        (
            "chunked_delta_grouped_d128_split",
            &chunked_grouped_d128_g,
            MatmulPrecision::Narrow,
        ),
    ] {
        for (backend_name, target, backend, ext) in codegen_targets {
            let program = compile_with(g, &target, precision);
            let mut compiled_any = false;
            for (eqn_idx, (_, plan)) in program.planned().enumerate() {
                if let Plan::Dispatches(dispatches) = plan {
                    for (d_idx, dispatch) in dispatches.iter().enumerate() {
                        let out_file =
                            dir.join(format!("{tag}_{backend_name}_{eqn_idx}_{d_idx}.{ext}"));
                        compile_kernel(dispatch.body(), backend, &out_file).unwrap_or_else(|e| {
                            panic!("{tag} on {backend_name} (eqn {eqn_idx} dispatch {d_idx}): {e}")
                        });
                        compiled_any = true;
                    }
                }
            }
            assert!(
                compiled_any,
                "{tag} on {backend_name}: expected at least 1 kernel"
            );
        }
    }

    let _ = std::fs::remove_dir_all(&dir);
}

fn verify_chunked_delta_scan_gqa_split_state(tiled: bool) {
    let tag = if tiled { "tiled" } else { "grouped" };
    let cases = [
        (
            format!("chunked_{tag}_l64_d64"),
            2usize,
            2usize,
            64usize,
            64usize,
            true,
        ),
        (format!("chunked_{tag}_l100_d64"), 2, 2, 100, 64, false),
        (format!("chunked_{tag}_l64_d128"), 2, 2, 64, 128, false),
    ];

    for (label, h_qk, n_rep, len, width, run_interp) in cases {
        let h = h_qk * n_rep;
        let (traced, ids) =
            build_gqa_scan_graph(ScanFamily::DeltaRule, h_qk, n_rep, len, width, tiled);
        let expected_rep = if tiled {
            ScanQkRepeat::Tiled(n_rep)
        } else {
            ScanQkRepeat::Grouped(n_rep)
        };

        // Build two distinct steps with nonzero initial state so step 1 carries step 0's `SideOut(0)`.
        let step_inputs = |step_seed: u64, s_vals: Vec<f32>| {
            let q_vals = pseudo_f32s(h_qk * len * width, 300 + step_seed * 10 + 1, 0.25);
            let k_vals = pseudo_f32s(h_qk * len * width, 300 + step_seed * 10 + 2, 0.25);
            let v_vals = pseudo_f32s(h * len * width, 300 + step_seed * 10 + 3, 0.4);
            let g_vals: Vec<f32> = pseudo_f32s(h * len, 300 + step_seed * 10 + 4, 0.15)
                .into_iter()
                .map(|x| -x.abs() - 0.05)
                .collect();
            let beta_vals: Vec<f32> = pseudo_f32s(h * len, 300 + step_seed * 10 + 5, 0.4)
                .into_iter()
                .map(|x| x.abs() * 0.5 + 0.1)
                .collect();
            let mut map = HashMap::new();
            map.insert(
                ids[0],
                Value::from(HostTensor::f32(vec![1, h_qk, len, width], q_vals.clone())),
            );
            map.insert(
                ids[1],
                Value::from(HostTensor::f32(vec![1, h_qk, len, width], k_vals.clone())),
            );
            map.insert(
                ids[2],
                Value::from(HostTensor::f32(vec![1, h, len, width], v_vals.clone())),
            );
            map.insert(
                ids[3],
                Value::from(HostTensor::f32(vec![1, h, len, 1], g_vals.clone())),
            );
            map.insert(
                ids[4],
                Value::from(HostTensor::f32(vec![1, h, len, 1], beta_vals.clone())),
            );
            map.insert(
                ids[5],
                Value::from(HostTensor::f32(vec![1, h, width, width], s_vals.clone())),
            );
            (map, [q_vals, k_vals, v_vals, g_vals, beta_vals, s_vals])
        };

        let init_s = pseudo_f32s(h * width * width, 299, 0.15);
        let (map0, raw0) = step_inputs(0, init_s.clone());
        let ref0 = eval(&traced, &map0, EvalOptions::default()).expect("traced eval step 0");
        let ref0_y = ref0.output.into_host().unwrap().as_f32().unwrap().to_vec();
        let ref0_s = ref0.state[0].as_host().unwrap().as_f32().unwrap().to_vec();

        let step1 = run_interp.then(|| {
            let (map1, raw1) = step_inputs(1, ref0_s.clone());
            let ref1 = eval(&traced, &map1, EvalOptions::default()).expect("traced eval step 1");
            let ref1_y = ref1.output.into_host().unwrap().as_f32().unwrap().to_vec();
            let ref1_s = ref1.state[0].as_host().unwrap().as_f32().unwrap().to_vec();
            (map1, raw1, ref1_y, ref1_s)
        });

        for (target_label, target) in gpu_targets() {
            let program = compile_with(&traced, &target, MatmulPrecision::Narrow);
            let g = program.graph();
            assert!(
                !g.eqns()
                    .iter()
                    .any(|e| matches!(e.op, OpKind::Broadcast { .. } | OpKind::Slice { .. })),
                "{label} on {target_label}: no Broadcast or Slice equations may remain"
            );
            let (scan_eqn, scan_plan) = program
                .planned()
                .find(|(e, _)| matches!(e.op, OpKind::Scan(_)))
                .expect("Scan eqn present");
            assert!(
                matches!(
                    scan_eqn.op,
                    OpKind::Scan(a) if a.qk_repeat == expected_rep && a.output == ScanOutput::SplitY
                ),
                "{label} on {target_label}: expected Scan({expected_rep:?}, SplitY), got {:?}",
                scan_eqn.op
            );
            assert!(
                program.planned().any(|(e, plan)| {
                    matches!(e.op, OpKind::SideOutput { index: 0, .. })
                        && matches!(plan, Plan::SideOutput { region } if *region == scan_eqn.out)
                }),
                "{label} on {target_label}: SideOutput(0) must be planned as Plan::SideOutput"
            );

            let Plan::Dispatches(dispatches) = scan_plan else {
                panic!("{label} on {target_label}: expected Plan::Dispatches");
            };

            if target_label == "wgpu" {
                // Non-matrix-unit target falls back to 1-dispatch streaming scan with qk_repeat + SplitY.
                assert_eq!(dispatches.len(), 1, "{label} on wgpu: 1 streaming dispatch");
                continue;
            }

            assert_eq!(
                dispatches.len(),
                3,
                "{label} on {target_label}: expected 3-dispatch DeltaChunk pipeline"
            );
            assert_eq!(
                dispatches.scratch().len(),
                2,
                "{label} on {target_label}: expected 2 scratch buffers"
            );
            assert_eq!(dispatches[0].binding().side_writes(), 0);
            assert_eq!(dispatches[1].binding().side_writes(), 0);
            assert_eq!(dispatches[2].binding().side_writes(), 1);
            for (stage_idx, dispatch) in dispatches.iter().enumerate() {
                let KernelChoice::Generated(KernelRequest::DeltaChunk(spec)) = dispatch.choice()
                else {
                    panic!(
                        "{label} on {target_label}: dispatch {stage_idx} not DeltaChunk: {:?}",
                        dispatch.choice()
                    );
                };
                assert_eq!(spec.qk_repeat, expected_rep);
                assert_eq!(spec.split_state, stage_idx == 2);
                match stage_idx {
                    0 => assert!(matches!(spec.stage, DeltaChunkStage::WyPrep { .. })),
                    1 => assert!(matches!(spec.stage, DeltaChunkStage::StateCarry { .. })),
                    2 => assert!(matches!(spec.stage, DeltaChunkStage::ChunkOut { .. })),
                    _ => unreachable!(),
                }
            }

            if target_label == "rocm" {
                let comp0 = eval(g, &map0, EvalOptions::default()).expect("compiled eval step 0");
                let comp0_y = comp0.output.into_host().unwrap().as_f32().unwrap().to_vec();
                let comp0_s = comp0.state[0].as_host().unwrap().as_f32().unwrap().to_vec();
                assert_eq!(
                    comp0_y.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    ref0_y.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "{label}: compiled graph step 0 y bit-exact"
                );
                assert_eq!(
                    comp0_s.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    ref0_s.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "{label}: compiled graph step 0 s_out bit-exact"
                );
                if let Some((ref map1, _, ref ref1_y, ref ref1_s)) = step1 {
                    let comp1 =
                        eval(g, map1, EvalOptions::default()).expect("compiled eval step 1");
                    let comp1_y = comp1.output.into_host().unwrap().as_f32().unwrap().to_vec();
                    let comp1_s = comp1.state[0].as_host().unwrap().as_f32().unwrap().to_vec();
                    assert_eq!(
                        comp1_y.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        ref1_y.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "{label}: compiled graph step 1 y bit-exact"
                    );
                    assert_eq!(
                        comp1_s.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        ref1_s.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "{label}: compiled graph step 1 s_out bit-exact"
                    );
                }
            }

            // Execute the 3 generated DeltaChunk KIR bodies (WyPrep -> StateCarry -> ChunkOut with
            // SideOut(0) for s_final) through the KIR interpreter across both carried steps on
            // `vulkan` (`FragmentLayout::Opaque`).
            if target_label == "vulkan" && run_interp {
                let run_pipeline_step = |step_raw: &[Vec<f32>; 6], s_in: &[f32]| {
                    let prep_elems = dispatches.scratch()[0].elems();
                    let carry_elems = dispatches.scratch()[1].elems();
                    let mut prep_buf = Buffer::from_f32s(&vec![f32::NAN; prep_elems]);
                    let mut carry_buf = Buffer::from_f32s(&vec![f32::NAN; carry_elems]);
                    let mut out_s_buf = Buffer::from_f32s(&vec![f32::NAN; h * width * width]);
                    let mut out_y_buf = Buffer::from_f32s(&vec![f32::NAN; h * len * width]);

                    let groups_of = |d: &poot_graph_plan::Dispatch| {
                        let wg = d.body().workgroup_size;
                        let grid = d.launch().grid;
                        [grid[0].div_ceil(wg[0]), grid[1].div_ceil(wg[1]), 1]
                    };

                    // Stage 1: WyPrep(k, v, g, beta -> prep)
                    let mut wy_bufs = vec![
                        Buffer::from_f32s(&step_raw[1]),
                        Buffer::from_f32s(&step_raw[2]),
                        Buffer::from_f32s(&step_raw[3]),
                        Buffer::from_f32s(&step_raw[4]),
                        prep_buf,
                    ];
                    run(
                        dispatches[0].body(),
                        groups_of(&dispatches[0]),
                        &mut wy_bufs,
                    )
                    .expect("WyPrep KIR interp");
                    prep_buf = wy_bufs.pop().unwrap();

                    // Stage 2: StateCarry(q, k, s_in, prep -> carry)
                    let mut sc_bufs = vec![
                        Buffer::from_f32s(&step_raw[0]),
                        Buffer::from_f32s(&step_raw[1]),
                        Buffer::from_f32s(s_in),
                        prep_buf,
                        carry_buf,
                    ];
                    run(
                        dispatches[1].body(),
                        groups_of(&dispatches[1]),
                        &mut sc_bufs,
                    )
                    .expect("StateCarry KIR interp");
                    carry_buf = sc_bufs.pop().unwrap();
                    prep_buf = sc_bufs.pop().unwrap();

                    // Stage 3: ChunkOut(q, k, prep, carry -> SideOut(0) s_final, Out y)
                    let mut co_bufs = vec![
                        Buffer::from_f32s(&step_raw[0]),
                        Buffer::from_f32s(&step_raw[1]),
                        prep_buf,
                        carry_buf,
                        out_s_buf,
                        out_y_buf,
                    ];
                    run(
                        dispatches[2].body(),
                        groups_of(&dispatches[2]),
                        &mut co_bufs,
                    )
                    .expect("ChunkOut KIR interp");
                    out_y_buf = co_bufs.pop().unwrap();
                    out_s_buf = co_bufs.pop().unwrap();

                    (out_y_buf.to_f32s().unwrap(), out_s_buf.to_f32s().unwrap())
                };

                let (got0_y, got0_s) = run_pipeline_step(&raw0, &init_s);
                assert_close_scaled(&got0_y, &ref0_y, 1e-4, &format!("{label} step 0 y"));
                assert_close_scaled(&got0_s, &ref0_s, 1e-4, &format!("{label} step 0 s_out"));

                // Step 1 feeds step 0's `SideOut(0)` state directly back as `s_in`.
                let (_, ref raw1, ref ref1_y, ref ref1_s) = *step1.as_ref().unwrap();
                let (got1_y, got1_s) = run_pipeline_step(raw1, &got0_s);
                assert_close_scaled(&got1_y, ref1_y, 1e-4, &format!("{label} step 1 y"));
                assert_close_scaled(&got1_s, ref1_s, 1e-4, &format!("{label} step 1 s_out"));
            }
        }
    }
}

/// POOT-1786 SC-002 (Grouped): chunked `DeltaChunk` (`len >= 64`, `dim in {64, 128}`) with
/// `ScanQkRepeat::Grouped` and `ScanOutput::SplitY` (`s_final` written via `SideOut(0)`) eliminates
/// `Broadcast` and `Slice` dispatches and matches `poot-eval` across 2 carried-state steps.
#[test]
fn chunked_delta_scan_gqa_grouped_split_state_matches_eval_across_two_steps() {
    verify_chunked_delta_scan_gqa_split_state(false);
}

/// POOT-1786 SC-002 (Tiled): chunked `DeltaChunk` (`len >= 64`, `dim in {64, 128}`) with
/// `ScanQkRepeat::Tiled` and `ScanOutput::SplitY` (`s_final` written via `SideOut(0)`) eliminates
/// `Broadcast` and `Slice` dispatches and matches `poot-eval` across 2 carried-state steps.
///
/// Mutation: map `Tiled` `qk_head` with `h / rep` instead of `h % h_k`, or omit the `SideOut(0)`
/// write in `ChunkOut`; this test goes red.
#[test]
fn chunked_delta_scan_gqa_tiled_split_state_matches_eval_across_two_steps() {
    verify_chunked_delta_scan_gqa_split_state(true);
}
