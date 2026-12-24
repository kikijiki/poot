//! POOT-1790 end-to-end planner, narrowing, decomposition, and KIR interpreter tests for grouped
//! indexed `SiblingContraction` (`SiblingKind::PackedIndexed` with `ExpertRows::{Grouped, GroupedRepeated}`)
//! lowered to `ContractionSpec::SiblingTiled` in both `SiblingOutput::Combined` and `SiblingOutput::Separate`
//! modes.

use std::collections::HashMap;
use std::sync::Arc;

use poot_eval::{EvalOptions, Value, eval};
use poot_graph_ir::decompose::decompose;
use poot_graph_ir::test_support::packed_graphs::{PackedExpertStack, packed_indexed_linear};
use poot_graph_ir::{
    Atom, Builder, ElementwiseBinOp, ExpertGrouping, FragmentDtype, Graph, IndexRange,
    MatmulPrecision, OpKind, OperandPrecision, RedOp, SiblingKind, SiblingOutput, Slot, TensorType,
    Traced, ValueId, ops,
};
use poot_graph_plan::{CompileLimits, CompileOptions, KernelChoice, Program, Target, compile};
use poot_kernel_ir::interp::{Buffer as InterpBuffer, run as interp_run};
use poot_kernelgen::{ContractionSpec, KernelRequest, Schedule, SiblingTiledWeights};
use poot_quant::test_support::packed::prescribed_scale_payload;
use poot_quant::{
    PackedPayload, PackedStack, PackedStackComponentRef, PackedWeight, StoredBytes, WeightFormat,
    packed_source_words,
};
use poot_target::{AmdArch, Backend, Queried};
use poot_tensor::{DType, HostTensor};
use poot_test_util::device_caps::{default_caps_for, vulkan_rdna3_igpu};
use poot_weights::{ExpertProj, MoeRole, WeightId, WeightRole};

const GATE_ID: WeightId = WeightId::layer(0, WeightRole::Moe(MoeRole::Stack(ExpertProj::Gate)));
const UP_ID: WeightId = WeightId::layer(0, WeightRole::Moe(MoeRole::Stack(ExpertProj::Up)));
const DOWN_ID: WeightId = WeightId::layer(0, WeightRole::Moe(MoeRole::Stack(ExpertProj::Down)));
const IDS2_GATE_ID: WeightId =
    WeightId::layer(1, WeightRole::Moe(MoeRole::Stack(ExpertProj::Gate)));

fn f32_values(count: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state >> 17;
            (((state >> 40) % 512) as f32 / 256.0 - 1.0) * scale
        })
        .collect()
}

fn make_stack(
    format: WeightFormat,
    experts: usize,
    shape: [usize; 2],
    seed: u64,
) -> Arc<PackedStack> {
    let d_q6_bits = poot_tensor::float::f32_to_f16(1.0 / 512.0).to_le_bytes();
    let owners: Vec<Arc<PackedPayload>> = (0..experts)
        .map(|e| {
            let base = prescribed_scale_payload(format, shape, seed + 13 * e as u64);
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
                        (role, StoredBytes::from(bytes))
                    })
                    .collect();
                PackedPayload::try_new(desc, srcs).unwrap()
            } else if format == WeightFormat::Q4_K {
                let desc = base.weight();
                let srcs: Vec<_> = desc
                    .sources()
                    .into_iter()
                    .map(|role| {
                        let mut bytes = base.bytes(role).to_vec();
                        for blk in bytes.as_chunks_mut::<144>().0 {
                            blk[0..2].copy_from_slice(&d_q6_bits);
                            blk[2..4].copy_from_slice(&d_q6_bits);
                        }
                        (role, StoredBytes::from(bytes))
                    })
                    .collect();
                PackedPayload::try_new(desc, srcs).unwrap()
            } else {
                base
            };
            Arc::new(payload)
        })
        .collect();
    Arc::new(PackedStack::try_new(owners).unwrap())
}

fn stacked_source_words(stack: &PackedStack) -> Vec<Vec<u32>> {
    let weight = stack.weight();
    weight
        .sources()
        .into_iter()
        .map(|role| {
            let slab = weight.slab_bytes(role);
            let mut bytes = Vec::with_capacity(slab * stack.experts());
            for expert in 0..stack.experts() {
                bytes.extend_from_slice(stack.owner(expert).bytes(role));
                bytes.resize((expert + 1) * slab, 0);
            }
            packed_source_words(&bytes)
        })
        .collect()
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
    positions.resize(layout.positions(), sentinel);
    tile_buckets.resize(layout.tiles(), experts as u32);
    positions.extend(tile_buckets);
    positions
}

fn rocm_unit_target() -> Target {
    let mut caps = poot_target::DeviceCaps::rocm_default();
    caps.matrix_units = Queried::Known(poot_target::MatrixUnits::amd("gfx1151", 32));
    caps.register_file = AmdArch::gfx1151().register_file();
    caps.subgroup = Queried::Known(poot_target::SubgroupSupport::Present {
        min_size: 32,
        max_size: 32,
    });
    caps.two_byte_floats = poot_target::TwoByteFloats::BOTH;
    Target::Gpu {
        backend: Backend::AmdGcn(AmdArch::gfx1151()),
        caps,
    }
}

fn rocm_strix_halo_target() -> Target {
    let mut caps = default_caps_for(Backend::AmdGcn(AmdArch::gfx1151()));
    caps.compute_units = Queried::Known(40);
    caps.lds_bytes_per_compute_unit = Queried::Known(32_768);
    Target::Gpu {
        backend: Backend::AmdGcn(AmdArch::gfx1151()),
        caps,
    }
}

fn vulkan_unit_target() -> Target {
    let mut caps = vulkan_rdna3_igpu();
    caps.compute_units = Queried::Unknown;
    caps.perf_calibration = poot_target::DeviceCaps::rocm_default().perf_calibration;
    Target::Gpu {
        backend: Backend::SpirvVulkan,
        caps,
    }
}

fn vulkan_strix_halo_target() -> Target {
    Target::Gpu {
        backend: Backend::SpirvVulkan,
        caps: vulkan_rdna3_igpu(),
    }
}

fn ptx_async_target() -> Target {
    let mut caps = default_caps_for(Backend::Nvptx);
    caps.matrix_units = Queried::Known(poot_target::MatrixUnits::nvidia((8, 0)));
    Target::Gpu {
        backend: Backend::Nvptx,
        caps,
    }
}

fn ptx_no_async_target() -> Target {
    let Target::Gpu { backend, mut caps } = ptx_async_target() else {
        unreachable!();
    };
    caps.async_global_to_lds = false;
    Target::Gpu { backend, caps }
}

#[expect(
    clippy::too_many_arguments,
    reason = "routed MoE fixture takes distinct dimension and metamorphic trace knobs"
)]
fn build_routed_moe_block(
    format: WeightFormat,
    tokens: usize,
    top_k: usize,
    experts: usize,
    n: usize,
    k: usize,
    up_first: bool,
    use_gelu: bool,
) -> Graph {
    let rows = tokens * top_k;
    let b = Builder::for_tests();
    let x = b
        .slot_named(Slot::Activation, "x", TensorType::f32(vec![tokens, k]))
        .unwrap();
    let ids = b
        .slot_named_ranged(
            Slot::Activation,
            "ids",
            TensorType::new(vec![rows], DType::I32),
            IndexRange::below(experts).unwrap(),
        )
        .unwrap();
    let nw = b.constant("nw", TensorType::f32(vec![k])).unwrap();
    let normed = ops::rmsnorm(&b, x, nw, 1e-6).unwrap();
    let routed_x = if top_k > 1 {
        b.reshape(
            b.broadcast(
                b.reshape(normed, vec![tokens, 1, k]).unwrap(),
                vec![tokens, top_k, k],
            )
            .unwrap(),
            vec![rows, k],
        )
        .unwrap()
    } else {
        normed
    };

    let gu_desc = PackedWeight::try_new(format, [n, k]).unwrap();
    let dn_desc = PackedWeight::try_new(format, [k, n]).unwrap();
    let gate_table = PackedExpertStack {
        stack: GATE_ID,
        descriptor: gu_desc,
        experts,
    };
    let up_table = PackedExpertStack {
        stack: UP_ID,
        descriptor: gu_desc,
        experts,
    };
    let down_table = PackedExpertStack {
        stack: DOWN_ID,
        descriptor: dn_desc,
        experts,
    };

    let (gate, up): (Traced, Traced) = if up_first {
        let u = packed_indexed_linear(&b, routed_x, ids, &up_table).unwrap();
        let g = packed_indexed_linear(&b, routed_x, ids, &gate_table).unwrap();
        (g, u)
    } else {
        let g = packed_indexed_linear(&b, routed_x, ids, &gate_table).unwrap();
        let u = packed_indexed_linear(&b, routed_x, ids, &up_table).unwrap();
        (g, u)
    };
    let act = if use_gelu {
        ops::gelu(&b, gate).unwrap()
    } else {
        ops::silu(&b, gate).unwrap()
    };
    let hidden = b.binary(ElementwiseBinOp::Mul, act, up).unwrap();
    let down = packed_indexed_linear(&b, hidden, ids, &down_table).unwrap();
    b.finish(down).unwrap()
}

fn bind_moe_inputs(
    g: &Graph,
    stacks: &[(WeightId, &Arc<PackedStack>)],
    nw: &[f32],
    x: &[f32],
    tokens: usize,
    k: usize,
    ids: &[i32],
) -> HashMap<ValueId, Value> {
    let mut inputs = HashMap::new();
    for &id in g.inputs() {
        let meta = g.meta(id);
        if meta.slot_key().is_some() {
            if g.aval(id).dtype == DType::F32 {
                inputs.insert(
                    id,
                    Value::Host(HostTensor::f32(vec![tokens, k], x.to_vec())),
                );
            } else if g.aval(id).dtype == DType::I32 {
                inputs.insert(
                    id,
                    Value::Host(HostTensor::i32(vec![ids.len()], ids.to_vec())),
                );
            }
        } else if let Some(wref) = meta.weight() {
            let &(_, stack) = stacks
                .iter()
                .find(|&&(wid, _)| wid == wref.id())
                .unwrap_or_else(|| panic!("unexpected weight ref {wref:?}"));
            let role = wref.source().expect("packed carrier has source role");
            inputs.insert(
                id,
                Value::PackedStack(PackedStackComponentRef::new(Arc::clone(stack), role)),
            );
        } else if meta.name().as_deref() == Some("nw") {
            inputs.insert(id, Value::Host(HostTensor::f32(vec![k], nw.to_vec())));
        }
    }
    inputs
}

fn eval_bits(g: &Graph, inputs: &HashMap<ValueId, Value>) -> Vec<u32> {
    let kept: HashMap<ValueId, Value> = g
        .inputs()
        .iter()
        .copied()
        .filter_map(|id| inputs.get(&id).cloned().map(|v| (id, v)))
        .collect();
    eval(g, &kept, EvalOptions::default())
        .expect("eval succeeds")
        .output
        .into_host()
        .unwrap()
        .as_f32()
        .unwrap()
        .iter()
        .map(|v| {
            assert!(v.is_finite(), "non-finite output {v}");
            v.to_bits()
        })
        .collect()
}

fn compile_with(g: &Graph, target: &Target, policy: MatmulPrecision) -> Program {
    let opts = CompileOptions::new(CompileLimits::STANDARD).with_matmul_precision(policy);
    compile(g, target, &opts).unwrap_or_else(|e| panic!("compile failed on {target:?}: {e}"))
}

#[test]
fn moe_grouped_gate_up_fuses_into_combined_sibling_tiled_and_narrows_with_oracle_parity() {
    let configs = [
        (
            WeightFormat::Q6_K,
            40usize,
            4usize,
            4usize,
            256usize,
            256usize,
            false,
        ),
        (
            WeightFormat::Q4_K,
            48usize,
            4usize,
            4usize,
            256usize,
            256usize,
            true,
        ),
        (
            WeightFormat::E2m1Row32,
            160usize,
            1usize,
            4usize,
            128usize,
            128usize,
            false,
        ),
    ];
    let targets = [
        ("rocm", rocm_unit_target()),
        ("vulkan", vulkan_unit_target()),
        ("ptx-no-async", ptx_no_async_target()),
    ];

    for (format, tokens, top_k, experts, n, k, use_gelu) in configs {
        let rows = tokens * top_k;
        let gate_stack = make_stack(format, experts, [n, k], 101);
        let up_stack = make_stack(format, experts, [n, k], 211);
        let down_stack = make_stack(format, experts, [k, n], 307);
        let nw = f32_values(k, 401, 0.5);
        let x = f32_values(tokens * k, 503, 0.35);
        let ids: Vec<i32> = (0..rows).map(|i| ((i * 3 + 1) % experts) as i32).collect();

        let g_fwd = build_routed_moe_block(format, tokens, top_k, experts, n, k, false, use_gelu);
        let g_rev = build_routed_moe_block(format, tokens, top_k, experts, n, k, true, use_gelu);
        let stacks = [
            (GATE_ID, &gate_stack),
            (UP_ID, &up_stack),
            (DOWN_ID, &down_stack),
        ];
        let inputs_fwd = bind_moe_inputs(&g_fwd, &stacks, &nw, &x, tokens, k, &ids);
        let inputs_rev = bind_moe_inputs(&g_rev, &stacks, &nw, &x, tokens, k, &ids);
        let exact_oracle = eval_bits(&g_fwd, &inputs_fwd);

        for (label, ref target) in targets {
            // 1. Narrow policy: gate + up + GLU fuse into Combined SiblingTiled reading F16 [T, K]
            //    and writing F16 [M, N] directly for `down` (zero [M, N] F32 `gate` intermediate).
            let prog = compile_with(&g_fwd, target, MatmulPrecision::Narrow);
            let prog_rev = compile_with(&g_rev, target, MatmulPrecision::Narrow);

            let sib_eqns: Vec<_> = prog
                .graph()
                .eqns()
                .iter()
                .filter(|e| matches!(e.op, OpKind::SiblingContraction { .. }))
                .collect();
            assert_eq!(
                sib_eqns.len(),
                1,
                "{format:?} {label} top_k={top_k}: expected 1 Combined SiblingContraction, got eqns: {:?}",
                prog.graph().eqns()
            );
            let sib_eqn = sib_eqns[0];
            assert_eq!(
                prog.graph().aval(sib_eqn.out),
                &TensorType::new(vec![rows, n], DType::F16),
                "{format:?} {label}: Combined SiblingContraction output must narrow to F16 for down"
            );
            let Atom::Value(act_id) = sib_eqn.inputs[0] else {
                unreachable!();
            };
            assert_eq!(
                prog.graph().aval(act_id),
                &TensorType::new(vec![tokens, k], DType::F16),
                "{format:?} {label}: Combined SiblingContraction must read unbroadcast F16 [T, K]"
            );
            assert!(
                matches!(
                    &sib_eqn.op,
                    OpKind::SiblingContraction {
                        kind: SiblingKind::PackedIndexed {
                            descriptors,
                            experts: e,
                            rows: r,
                        },
                        prologue: None,
                        output: SiblingOutput::Combined { siblings: 2, .. },
                        precision: OperandPrecision::Narrow(FragmentDtype::F16),
                    } if descriptors.len() == 2
                        && *e == experts
                        && r.grouped_block().is_some()
                        && r.row_divisor() == top_k
                ),
                "{format:?} {label}: unexpected SiblingContraction op {:?}",
                sib_eqn.op
            );

            match prog.kernel_choice(sib_eqn) {
                KernelChoice::Generated(KernelRequest::Contraction(
                    ContractionSpec::SiblingTiled(spec),
                )) => {
                    assert!(spec.combined.is_some(), "{format:?} {label}");
                    assert_eq!(spec.activation_stored, Some(FragmentDtype::F16));
                    assert!(matches!(spec.schedule, Schedule::FragmentTiled { .. }));
                    assert!(matches!(
                        spec.weights,
                        SiblingTiledWeights::PackedIndexed {
                            format: f,
                            experts: e,
                            act_row_divisor: d,
                        } if f == format && e == experts && d == top_k
                    ));
                }
                other => panic!("{format:?} {label}: expected SiblingTiled, got {other:?}"),
            }

            // Metamorphic check: up-first trace also fuses into 1 Combined SiblingContraction and evaluates identically.
            assert_eq!(
                prog_rev
                    .graph()
                    .eqns()
                    .iter()
                    .filter(|e| matches!(e.op, OpKind::SiblingContraction { .. }))
                    .count(),
                1,
                "{format:?} {label}: up-first trace must also fuse"
            );

            // Decompose round-trip + bit-for-bit oracle parity against un-narrowed Narrow target.
            let operand_types: Vec<TensorType> = sib_eqn
                .inputs
                .iter()
                .map(|a| match a {
                    Atom::Value(id) => prog.graph().aval(*id).clone(),
                    Atom::Lit(s) => s.ty(),
                })
                .collect();
            assert!(
                decompose(
                    &sib_eqn.op,
                    &operand_types,
                    poot_graph_ir::TraceLimits::for_tests()
                )
                .expect("decompose succeeds")
                .is_some(),
                "{format:?} {label}: Combined PackedIndexed SiblingContraction must decompose"
            );

            let Target::Gpu { backend, mut caps } = *target else {
                unreachable!();
            };
            caps.two_byte_floats = poot_target::TwoByteFloats::NONE;
            let no_half_prog = compile_with(
                &g_fwd,
                &Target::Gpu { backend, caps },
                MatmulPrecision::Narrow,
            );
            let got_bits = eval_bits(prog.graph(), &inputs_fwd);
            assert_eq!(
                got_bits,
                eval_bits(no_half_prog.graph(), &inputs_fwd),
                "{format:?} {label}: Narrow+F16 Combined SiblingContraction bit-exact vs Narrow F32-storage"
            );
            assert_eq!(
                got_bits,
                eval_bits(prog_rev.graph(), &inputs_rev),
                "{format:?} {label}: up-first trace bit-exact vs gate-first trace"
            );

            // 2. Exact policy: bit-for-bit parity with original unfused graph.
            let exact_prog = compile_with(&g_fwd, target, MatmulPrecision::Exact);
            assert_eq!(
                eval_bits(exact_prog.graph(), &inputs_fwd),
                exact_oracle,
                "{format:?} {label}: Exact compiled graph bit-exact vs unfused oracle"
            );
        }
    }

    // 3. Direct KIR interpreter check on a scalar-tiled (`RegisterTiled`) compiled Combined SiblingTiled
    //    dispatch (including out-of-range invalid expert ID NaN row poisoning).
    let format = WeightFormat::E2m1Row32;
    let (tokens, top_k, experts, n, k) = (32usize, 4usize, 4usize, 64usize, 64usize);
    let rows = tokens * top_k;
    let gate_stack = make_stack(format, experts, [n, k], 601);
    let up_stack = make_stack(format, experts, [n, k], 701);
    let x = f32_values(tokens * k, 901, 0.3);
    let mut ids: Vec<i32> = (0..rows).map(|r| (r % experts) as i32).collect();
    ids[2] = -1;
    ids[rows - 1] = experts as i32;

    let g = build_routed_moe_block(format, tokens, top_k, experts, n, k, false, false);
    let Target::Gpu {
        backend,
        caps: mut scalar_caps,
    } = rocm_unit_target()
    else {
        unreachable!();
    };
    scalar_caps.matrix_units = Queried::Known(poot_target::MatrixUnits::NONE);
    scalar_caps.compute_units = Queried::Unknown;
    let prog = compile_with(
        &g,
        &Target::Gpu {
            backend,
            caps: scalar_caps,
        },
        MatmulPrecision::Exact,
    );
    let (sib_eqn, sib_plan) = prog
        .planned()
        .find(|(e, _)| matches!(e.op, OpKind::SiblingContraction { .. }))
        .expect("planned Combined SiblingContraction");
    let dispatch = &sib_plan.dispatches()[0];
    let body = dispatch.body();
    let launch = dispatch.launch();

    // Feed exact rmsnorm(x, 1.0) into the interpreter and verify NaN poisoning on invalid expert rows.
    let mut normed_f32 = vec![0.0f32; tokens * k];
    for t in 0..tokens {
        let row = &x[t * k..(t + 1) * k];
        let mean_sq = row.iter().map(|v| v * v).sum::<f32>() / (k as f32);
        let inv = 1.0 / (mean_sq + 1e-6).sqrt();
        for kk in 0..k {
            normed_f32[t * k + kk] = row[kk] * inv;
        }
    }
    let OpKind::SiblingContraction {
        kind: SiblingKind::PackedIndexed { rows: exp_rows, .. },
        ..
    } = &sib_eqn.op
    else {
        unreachable!();
    };
    let block = exp_rows.grouped_block().unwrap();
    let group_words = build_expert_grouping_words(&ids, experts, block);
    let group_i32: Vec<i32> = group_words.into_iter().map(|w| w as i32).collect();

    let mut args = Vec::new();
    args.push(InterpBuffer::from_f32s(&normed_f32));
    for words in stacked_source_words(&gate_stack) {
        args.push(InterpBuffer::from_u32s(&words));
    }
    for words in stacked_source_words(&up_stack) {
        args.push(InterpBuffer::from_u32s(&words));
    }
    args.push(InterpBuffer::from_i32s(&group_i32));
    args.push(InterpBuffer::from_u32s(&launch.meta));
    args.push(InterpBuffer::from_f32s(&vec![0.0f32; rows * n]));

    let wg = [
        launch.grid[0] / body.workgroup_size[0],
        launch.grid[1] / body.workgroup_size[1],
        launch.grid[2] / body.workgroup_size[2],
    ];
    interp_run(body, wg, &mut args).expect("Combined SiblingTiled KIR interp");
    let got = args.last().unwrap().to_f32s().unwrap();

    for r in 0..rows {
        let row_slice = &got[r * n..(r + 1) * n];
        if r == 2 || r == rows - 1 {
            assert!(
                row_slice.iter().all(|v| v.is_nan()),
                "invalid expert row {r} must be NaN-poisoned, got {row_slice:?}"
            );
        } else {
            assert!(
                row_slice.iter().all(|v| v.is_finite()),
                "valid expert row {r} must be finite, got {row_slice:?}"
            );
        }
    }
}

#[test]
fn moe_grouped_separate_projections_fuse_into_separate_sibling_tiled_with_independent_narrow_outputs()
 {
    let format = WeightFormat::Q8_0;
    let (tokens, top_k, experts, k) = (48usize, 4usize, 4usize, 256usize);
    let (n_a, n_b) = (128usize, 96usize);
    let rows = tokens * top_k;

    let b = Builder::for_tests();
    let x = b
        .slot_named(Slot::Activation, "x", TensorType::f32(vec![tokens, k]))
        .unwrap();
    let ids = b
        .slot_named_ranged(
            Slot::Activation,
            "ids",
            TensorType::new(vec![rows], DType::I32),
            IndexRange::below(experts).unwrap(),
        )
        .unwrap();
    let nw = b.constant("nw", TensorType::f32(vec![k])).unwrap();
    let normed = ops::rmsnorm(&b, x, nw, 1e-6).unwrap();
    let routed_x = b
        .reshape(
            b.broadcast(
                b.reshape(normed, vec![tokens, 1, k]).unwrap(),
                vec![tokens, top_k, k],
            )
            .unwrap(),
            vec![rows, k],
        )
        .unwrap();

    let table_a = PackedExpertStack {
        stack: GATE_ID,
        descriptor: PackedWeight::try_new(format, [n_a, k]).unwrap(),
        experts,
    };
    let table_b = PackedExpertStack {
        stack: UP_ID,
        descriptor: PackedWeight::try_new(format, [n_b, k]).unwrap(),
        experts,
    };
    let table_down = PackedExpertStack {
        stack: DOWN_ID,
        descriptor: PackedWeight::try_new(format, [k, n_a]).unwrap(),
        experts,
    };

    // Projection A (128 wide) with SiLU feeds narrowed `down` (so sibling 0 narrows to F16),
    // while independent projection B (32 wide) feeds an F32 reduction (so sibling 1 stays F32).
    let proj_a = ops::silu(
        &b,
        packed_indexed_linear(&b, routed_x, ids, &table_a).unwrap(),
    )
    .unwrap();
    let down = packed_indexed_linear(&b, proj_a, ids, &table_down).unwrap();
    let proj_b = packed_indexed_linear(&b, routed_x, ids, &table_b).unwrap();
    let b_sum = b.reduce(RedOp::Sum, proj_b, 1, true).unwrap();
    let b_bc = b.broadcast(b_sum, vec![rows, k]).unwrap();
    let out = b.binary(ElementwiseBinOp::Add, down, b_bc).unwrap();
    let g = b.finish(out).unwrap();

    let stack_a = make_stack(format, experts, [n_a, k], 11);
    let stack_b = make_stack(format, experts, [n_b, k], 29);
    let stack_down = make_stack(format, experts, [k, n_a], 47);
    let nw_vals = f32_values(k, 59, 0.5);
    let x_vals = f32_values(tokens * k, 71, 0.3);
    let ids_vals: Vec<i32> = (0..rows).map(|i| (i % experts) as i32).collect();
    let stacks = [
        (GATE_ID, &stack_a),
        (UP_ID, &stack_b),
        (DOWN_ID, &stack_down),
    ];
    let inputs = bind_moe_inputs(&g, &stacks, &nw_vals, &x_vals, tokens, k, &ids_vals);

    for (label, target) in [
        ("rocm", rocm_unit_target()),
        ("vulkan", vulkan_unit_target()),
    ] {
        let prog = compile_with(&g, &target, MatmulPrecision::Narrow);
        let sib_eqn = prog
            .graph()
            .eqns()
            .iter()
            .find(|e| matches!(e.op, OpKind::SiblingContraction { .. }))
            .unwrap_or_else(|| {
                panic!(
                    "{label}: expected Separate SiblingContraction, got eqns: {:?}",
                    prog.graph().eqns()
                )
            });
        assert!(
            matches!(
                &sib_eqn.op,
                OpKind::SiblingContraction {
                    kind: SiblingKind::PackedIndexed { descriptors, rows: r, .. },
                    output: SiblingOutput::Separate { epilogues },
                    precision: OperandPrecision::Narrow(FragmentDtype::F16),
                    ..
                } if descriptors.len() == 2 && epilogues.len() == 2 && r.row_divisor() == top_k
            ),
            "{label}: unexpected op {:?}",
            sib_eqn.op
        );
        let side_eqn = prog
            .graph()
            .eqns()
            .iter()
            .find(|e| matches!(e.op, OpKind::SideOutput { index: 0, .. }))
            .expect("SideOutput 0");
        assert_eq!(prog.graph().aval(sib_eqn.out).dtype, DType::F16, "{label}");
        assert_eq!(prog.graph().aval(side_eqn.out).dtype, DType::F32, "{label}");

        let Target::Gpu { backend, mut caps } = target else {
            unreachable!();
        };
        caps.two_byte_floats = poot_target::TwoByteFloats::NONE;
        let no_half_prog =
            compile_with(&g, &Target::Gpu { backend, caps }, MatmulPrecision::Narrow);
        assert_eq!(
            eval_bits(prog.graph(), &inputs),
            eval_bits(no_half_prog.graph(), &inputs),
            "{label}: Separate PackedIndexed SiblingTiled bit-exact parity"
        );
    }
}

#[test]
fn moe_grouped_sibling_tiled_near_misses_and_k_loop_depth_guard() {
    // 1. Distinct `ids` slots produce distinct `ExpertGroup` buffers and must NOT fuse.
    let (tokens, top_k, experts, n, k) = (40usize, 4usize, 4usize, 64usize, 256usize);
    let rows = tokens * top_k;
    let b = Builder::for_tests();
    let x = b
        .slot_named(Slot::Activation, "x", TensorType::f32(vec![tokens, k]))
        .unwrap();
    let ids1 = b
        .slot_named_ranged(
            Slot::Activation,
            "ids1",
            TensorType::new(vec![rows], DType::I32),
            IndexRange::below(experts).unwrap(),
        )
        .unwrap();
    let ids2 = b
        .slot_named_ranged(
            Slot::Activation,
            "ids2",
            TensorType::new(vec![rows], DType::I32),
            IndexRange::below(experts).unwrap(),
        )
        .unwrap();
    let routed_x = b
        .reshape(
            b.broadcast(
                b.reshape(x, vec![tokens, 1, k]).unwrap(),
                vec![tokens, top_k, k],
            )
            .unwrap(),
            vec![rows, k],
        )
        .unwrap();
    let desc = PackedWeight::try_new(WeightFormat::Q6_K, [n, k]).unwrap();
    let g1 = packed_indexed_linear(
        &b,
        routed_x,
        ids1,
        &PackedExpertStack {
            stack: GATE_ID,
            descriptor: desc,
            experts,
        },
    )
    .unwrap();
    let u2 = packed_indexed_linear(
        &b,
        routed_x,
        ids2,
        &PackedExpertStack {
            stack: IDS2_GATE_ID,
            descriptor: desc,
            experts,
        },
    )
    .unwrap();
    let out = b
        .binary(ElementwiseBinOp::Mul, ops::silu(&b, g1).unwrap(), u2)
        .unwrap();
    let g_distinct_ids = b.finish(out).unwrap();
    let prog = compile_with(
        &g_distinct_ids,
        &rocm_unit_target(),
        MatmulPrecision::Narrow,
    );
    assert_eq!(
        prog.graph()
            .eqns()
            .iter()
            .filter(|e| matches!(e.op, OpKind::SiblingContraction { .. }))
            .count(),
        0,
        "distinct ExpertGroup buffers must not fuse into SiblingContraction"
    );

    // 2. Real Qwen4-35B-A3B MoE dimensions (`E = 256, N = 512, K = 2048, top_k = 8`, default
    //    `declare_precision = false` on 40-CU Strix Halo ROCm & Vulkan):
    //    - At `T = 16` (`M = 128`), `block = 16` declines `Combined` to preserve `depth = 64`.
    //    - At `T = 1024` (`M = 8192`), `block = 32` fuses into 1 `Combined` `SiblingContraction`
    //      (`Schedule::FragmentTiled`, `2x2` microtile, `depth = 64`) reading unbroadcast `F16 [1024, 2048]`
    //      and writing `F16 [8192, 512]`.
    let g_short = build_routed_moe_block(WeightFormat::Q6_K, 16, 8, 256, 512, 2048, false, false);
    let prog_short = compile_with(
        &g_short,
        &vulkan_strix_halo_target(),
        MatmulPrecision::Narrow,
    );
    assert_eq!(
        prog_short
            .graph()
            .eqns()
            .iter()
            .filter(|e| matches!(e.op, OpKind::SiblingContraction { .. }))
            .count(),
        0,
        "block=16 Q6_K Combined must decline rather than halving K-loop round depth from 64 to 32"
    );

    let g_prefill =
        build_routed_moe_block(WeightFormat::Q6_K, 1024, 8, 256, 512, 2048, false, false);
    for (label, target) in [
        ("rocm", rocm_strix_halo_target()),
        ("vulkan", vulkan_strix_halo_target()),
    ] {
        let prog_prefill = compile_with(&g_prefill, &target, MatmulPrecision::Narrow);
        let sibs: Vec<_> = prog_prefill
            .graph()
            .eqns()
            .iter()
            .filter(|e| matches!(e.op, OpKind::SiblingContraction { .. }))
            .collect();
        assert_eq!(
            sibs.len(),
            1,
            "{label} T=1024 real MoE shape must fuse into 1 Combined SiblingContraction"
        );
        assert_eq!(
            prog_prefill.graph().aval(sibs[0].out),
            &TensorType::new(vec![8192, 512], DType::F16),
            "{label} T=1024 Combined output must narrow to F16"
        );
    }

    // 3. On `async_global_to_lds` PTX targets where unfused contractions run 2-stage `DoubleAsync`,
    //    `single_tiled_plan` preserves `DoubleAsync` rather than degrading to 1-stage `SiblingTiled`.
    let g_ptx = build_routed_moe_block(WeightFormat::Q6_K, 128, 4, 8, 256, 256, false, false);
    let prog_ptx = compile_with(&g_ptx, &ptx_async_target(), MatmulPrecision::Narrow);
    assert_eq!(
        prog_ptx
            .graph()
            .eqns()
            .iter()
            .filter(|e| matches!(e.op, OpKind::SiblingContraction { .. }))
            .count(),
        0,
        "async_global_to_lds PTX target must preserve 2-stage DoubleAsync contractions"
    );
}
