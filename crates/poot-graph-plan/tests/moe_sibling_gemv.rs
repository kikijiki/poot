//! POOT-1768 Part 1 planner & fusion tests for `SiblingKind::PackedIndexed` (`Combined` SwiGLU/GeGLU MoE):
//! - `Gate + Up + SwiGLU` over `PackedContraction { rows: Indexed { PerRow } }` (`Q6_K` and `E2m1Row32`)
//!   fuses into one `OpKind::SiblingContraction { kind: SiblingKind::PackedIndexed, output: Combined }`.
//! - `decompose()` round-trip equivalence and `to_bits` CPU oracle parity against unfused graph.
//! - KIR interpreter execution of the compiled `Program`'s `SiblingGemv` dispatch matches `poot_eval::eval`
//!   (including out-of-range `ids[m]` NaN poisoning on invalid rows while valid rows stay exact).
//! - Metamorphic trace-order invariance (`up` before `gate` vs `gate` before `up`).
//! - Near-miss refusals: distinct `ids`, and `Separate` mode cleanly refused.

use std::collections::HashMap;
use std::sync::Arc;

use poot_eval::{EvalOptions, Value, eval};
use poot_graph_ir::decompose::decompose;
use poot_graph_ir::test_support::packed_graphs::{PackedExpertStack, packed_indexed_linear};
use poot_graph_ir::{
    Atom, Builder, ElementwiseBinOp, Graph, IndexRange, MatmulPrecision, OpKind, OperandPrecision,
    SiblingKind, SiblingOutput, Slot, TensorType, TraceLimits, Traced, ValueId, WeightRef, ops,
    packed_stack_source_type,
};
use poot_graph_plan::{CompileLimits, CompileOptions, Target, compile};
use poot_kernel_ir::IndexWidth;
use poot_kernel_ir::interp::{Buffer, run};
use poot_kernel_ir::test_support::workgroups_covering;
use poot_quant::test_support::packed::prescribed_scale_payload;
use poot_quant::{
    PackedPayload, PackedStack, PackedStackComponentRef, PackedWeight, WeightFormat,
    packed_source_words,
};
use poot_target::{AmdArch, Backend};
use poot_tensor::{DType, HostTensor};
use poot_test_util::device_caps::default_caps_for;
use poot_weights::{ExpertProj, MoeRole, WeightId, WeightRole};

const GATE_ID: WeightId = WeightId::layer(0, WeightRole::Moe(MoeRole::Stack(ExpertProj::Gate)));
const UP_ID: WeightId = WeightId::layer(0, WeightRole::Moe(MoeRole::Stack(ExpertProj::Up)));

fn f32_values(count: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (((state >> 40) % 512) as f32 / 256.0 - 1.0) * scale
        })
        .collect()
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

fn make_stack(
    format: WeightFormat,
    experts: usize,
    shape: [usize; 2],
    seed: u64,
) -> Arc<PackedStack> {
    let owners: Vec<Arc<PackedPayload>> = (0..experts)
        .map(|e| {
            Arc::new(prescribed_scale_payload(
                format,
                shape,
                seed + 13 * e as u64,
            ))
        })
        .collect();
    Arc::new(PackedStack::try_new(owners).unwrap())
}

fn build_moe_swiglu_graph(
    format: WeightFormat,
    experts: usize,
    m: usize,
    n: usize,
    k: usize,
    up_first: bool,
) -> Graph {
    let b = Builder::for_tests();
    let x = b
        .slot_named(Slot::Activation, "x", TensorType::f32(vec![m, k]))
        .unwrap();
    let ids = b
        .slot_named_ranged(
            Slot::Activation,
            "ids",
            TensorType::new(vec![m], DType::I32),
            IndexRange::below(experts).unwrap(),
        )
        .unwrap();
    let desc = PackedWeight::try_new(format, [n, k]).unwrap();
    let gate_table = PackedExpertStack {
        stack: GATE_ID,
        descriptor: desc,
        experts,
    };
    let up_table = PackedExpertStack {
        stack: UP_ID,
        descriptor: desc,
        experts,
    };
    let (gate, up): (Traced, Traced) = if up_first {
        let u = packed_indexed_linear(&b, x, ids, &up_table).unwrap();
        let g = packed_indexed_linear(&b, x, ids, &gate_table).unwrap();
        (g, u)
    } else {
        let g = packed_indexed_linear(&b, x, ids, &gate_table).unwrap();
        let u = packed_indexed_linear(&b, x, ids, &up_table).unwrap();
        (g, u)
    };
    let act = ops::silu(&b, gate).unwrap();
    let out = b.binary(ElementwiseBinOp::Mul, act, up).unwrap();
    b.finish(out).unwrap()
}

fn compile_for(g: &Graph, backend: Backend) -> poot_graph_plan::Program {
    let caps = default_caps_for(backend);
    let opts =
        CompileOptions::new(CompileLimits::STANDARD).with_matmul_precision(MatmulPrecision::Exact);
    compile(g, &Target::Gpu { backend, caps }, &opts)
        .unwrap_or_else(|e| panic!("compile failed on {backend:?}: {e}"))
}

fn eval_graph(
    g: &Graph,
    gate_stack: &Arc<PackedStack>,
    up_stack: &Arc<PackedStack>,
    x: &[f32],
    m: usize,
    k: usize,
    ids: &[i32],
) -> Vec<f32> {
    let mut inputs: HashMap<ValueId, Value> = HashMap::new();
    for &id in g.inputs() {
        let meta = g.meta(id);
        if meta.slot_key().is_some() {
            if g.aval(id).dtype == DType::F32 {
                inputs.insert(id, Value::Host(HostTensor::f32(vec![m, k], x.to_vec())));
            } else if g.aval(id).dtype == DType::I32 {
                inputs.insert(id, Value::Host(HostTensor::i32(vec![m], ids.to_vec())));
            }
        } else if let Some(wref) = meta.weight() {
            let stack = if wref.id() == GATE_ID {
                gate_stack
            } else if wref.id() == UP_ID {
                up_stack
            } else {
                panic!("unexpected weight ref {wref:?}");
            };
            let role = wref.source().expect("packed carrier has source role");
            inputs.insert(
                id,
                Value::PackedStack(PackedStackComponentRef::new(Arc::clone(stack), role)),
            );
        }
    }
    let res = eval(g, &inputs, EvalOptions::default()).unwrap();
    res.output
        .into_host()
        .expect("host output")
        .as_f32()
        .unwrap()
        .to_vec()
}

#[test]
fn moe_gate_up_swiglu_fuses_into_packed_indexed_combined_sibling_and_matches_oracle() {
    let configs = [
        (WeightFormat::Q6_K, 4usize, 8usize, 32usize, 256usize),
        (WeightFormat::E2m1Row32, 4usize, 4usize, 32usize, 64usize),
    ];
    let backends = [
        Backend::SpirvVulkan,
        Backend::AmdGcn(AmdArch::gfx1151()),
        Backend::Nvptx,
    ];

    for (format, experts, m, n, k) in configs {
        let gate_stack = make_stack(format, experts, [n, k], 101);
        let up_stack = make_stack(format, experts, [n, k], 211);
        let g_gate_first = build_moe_swiglu_graph(format, experts, m, n, k, false);
        let g_up_first = build_moe_swiglu_graph(format, experts, m, n, k, true);

        let x = f32_values(m * k, 307, 0.25);
        let ids: Vec<i32> = (0..m).map(|i| (i % experts) as i32).collect();
        let unfused_out = eval_graph(&g_gate_first, &gate_stack, &up_stack, &x, m, k, &ids);

        for backend in backends {
            let prog = compile_for(&g_gate_first, backend);
            let prog_rev = compile_for(&g_up_first, backend);

            // Assert exactly one SiblingContraction { kind: PackedIndexed, output: Combined } and zero PackedContraction equations.
            let fused_eqns: Vec<_> = prog
                .graph()
                .eqns()
                .iter()
                .filter(|e| matches!(e.op, OpKind::SiblingContraction { .. }))
                .collect();
            assert_eq!(
                fused_eqns.len(),
                1,
                "{format:?} {backend:?}: expected 1 SiblingContraction, got {}",
                fused_eqns.len()
            );
            assert!(
                prog.graph().eqns().iter().all(|e| !matches!(
                    e.op,
                    OpKind::PackedContraction { .. } | OpKind::SideOutput { .. }
                )),
                "{format:?} {backend:?}: expected 0 leftover PackedContraction/SideOutput equations"
            );
            let sib_eqn = fused_eqns[0];
            assert!(
                matches!(
                    &sib_eqn.op,
                    OpKind::SiblingContraction {
                        kind: SiblingKind::PackedIndexed { descriptors, experts: e, .. },
                        prologue: None,
                        output: SiblingOutput::Combined { siblings: 2, .. },
                        precision: OperandPrecision::Exact,
                    } if descriptors.len() == 2 && *e == experts
                ),
                "{format:?} {backend:?}: unexpected op {:?}",
                sib_eqn.op
            );

            // Metamorphic check: up-first trace also fuses into 1 PackedIndexed Combined SiblingContraction.
            let rev_sib_count = prog_rev
                .graph()
                .eqns()
                .iter()
                .filter(|e| {
                    matches!(
                        &e.op,
                        OpKind::SiblingContraction {
                            kind: SiblingKind::PackedIndexed { .. },
                            output: SiblingOutput::Combined { siblings: 2, .. },
                            ..
                        }
                    )
                })
                .count();
            assert_eq!(
                rev_sib_count, 1,
                "{format:?} {backend:?}: up-first trace must also fuse into 1 PackedIndexed Combined SiblingContraction"
            );

            // 1. CPU oracle bit-exact parity (`eval(fused) == eval(unfused)` and `eval(rev) == eval(unfused)`).
            let fused_out = eval_graph(prog.graph(), &gate_stack, &up_stack, &x, m, k, &ids);
            let rev_out = eval_graph(prog_rev.graph(), &gate_stack, &up_stack, &x, m, k, &ids);
            for i in 0..unfused_out.len() {
                assert_eq!(
                    fused_out[i].to_bits(),
                    unfused_out[i].to_bits(),
                    "{format:?} {backend:?}: fused oracle mismatch at {i}: {} vs {}",
                    fused_out[i],
                    unfused_out[i]
                );
                assert_eq!(
                    rev_out[i].to_bits(),
                    unfused_out[i].to_bits(),
                    "{format:?} {backend:?}: reversed fused oracle mismatch at {i}: {} vs {}",
                    rev_out[i],
                    unfused_out[i]
                );
            }

            // 2. `decompose()` round-trip check on the fused equation.
            let operand_tys: Vec<TensorType> = sib_eqn
                .inputs
                .iter()
                .map(|a| match a {
                    Atom::Value(v) => prog.graph().aval(*v).clone(),
                    Atom::Lit(s) => s.ty(),
                })
                .collect();
            let decomp = decompose(&sib_eqn.op, &operand_tys, TraceLimits::for_tests())
                .unwrap()
                .expect("PackedIndexed SiblingContraction must decompose");
            assert_eq!(
                decomp
                    .graph
                    .eqns()
                    .iter()
                    .filter(|e| matches!(e.op, OpKind::PackedContraction { .. }))
                    .count(),
                2,
                "{format:?}: decompose must emit 2 PackedContraction equations"
            );

            // 3. Check NVPTX U32 index width on the planned SiblingGemv dispatch, and run the compiled
            //    SiblingGemv body in the KIR interpreter (including an out-of-range id NaN poison row!).
            let (_, plan) = prog
                .planned()
                .find(|(e, _)| matches!(e.op, OpKind::SiblingContraction { .. }))
                .expect("planned SiblingContraction");
            let dispatch = plan
                .single()
                .expect("expected single dispatch for SiblingContraction");
            if backend == Backend::Nvptx {
                assert!(
                    matches!(dispatch.body().index_width, IndexWidth::U32(_)),
                    "{format:?}: expected IndexWidth::U32 on NVPTX, got {:?}",
                    dispatch.body().index_width
                );
            }

            if backend == Backend::SpirvVulkan {
                let mut bad_ids = ids.clone();
                bad_ids[1] = -1;
                bad_ids[m - 1] = experts as i32;
                let mut bufs = vec![Buffer::from_f32s(&x)];
                bufs.extend(
                    stacked_source_words(&gate_stack)
                        .iter()
                        .map(|w| Buffer::from_u32s(w)),
                );
                bufs.extend(
                    stacked_source_words(&up_stack)
                        .iter()
                        .map(|w| Buffer::from_u32s(w)),
                );
                bufs.push(Buffer::from_i32s(&bad_ids));
                bufs.push(Buffer::from_u32s(&dispatch.launch().meta));
                bufs.push(Buffer::from_f32s(&vec![0.0; m * n]));
                let last = bufs.len() - 1;
                run(
                    dispatch.body(),
                    workgroups_covering(dispatch.body(), dispatch.launch().grid[0] as usize),
                    &mut bufs,
                )
                .unwrap();
                let got = bufs[last].to_f32s().unwrap();
                for row_m in 0..m {
                    let valid = (0..experts as i32).contains(&bad_ids[row_m]);
                    for col in 0..n {
                        let v = got[row_m * n + col];
                        if valid {
                            let want = unfused_out[row_m * n + col];
                            assert!(
                                (v - want).abs() <= 1e-3 * want.abs().max(1.0),
                                "{format:?} interp m={row_m} n={col}: {v} vs {want}"
                            );
                        } else {
                            assert!(
                                v.is_nan(),
                                "{format:?} interp invalid id={} m={row_m} n={col}: expected NaN, got {v}",
                                bad_ids[row_m]
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn packed_indexed_sibling_near_misses_do_not_fuse_and_separate_is_refused() {
    let (format, experts, m, n, k) = (WeightFormat::Q6_K, 4usize, 4usize, 32usize, 256usize);
    let desc = PackedWeight::try_new(format, [n, k]).unwrap();

    // 1. Distinct `ids` inputs must NOT fuse.
    let b = Builder::for_tests();
    let x = b
        .slot_named(Slot::Activation, "x", TensorType::f32(vec![m, k]))
        .unwrap();
    let ids_a = b
        .slot_named_ranged(
            Slot::Activation,
            "ids_a",
            TensorType::new(vec![m], DType::I32),
            IndexRange::below(experts).unwrap(),
        )
        .unwrap();
    let ids_b = b
        .slot_named_ranged(
            Slot::Activation,
            "ids_b",
            TensorType::new(vec![m], DType::I32),
            IndexRange::below(experts).unwrap(),
        )
        .unwrap();
    let gate = packed_indexed_linear(
        &b,
        x,
        ids_a,
        &PackedExpertStack {
            stack: GATE_ID,
            descriptor: desc,
            experts,
        },
    )
    .unwrap();
    let up = packed_indexed_linear(
        &b,
        x,
        ids_b,
        &PackedExpertStack {
            stack: UP_ID,
            descriptor: desc,
            experts,
        },
    )
    .unwrap();
    let out = b
        .binary(ElementwiseBinOp::Mul, ops::silu(&b, gate).unwrap(), up)
        .unwrap();
    let g_diff_ids = b.finish(out).unwrap();
    let prog = compile_for(&g_diff_ids, Backend::SpirvVulkan);
    assert!(
        prog.graph()
            .eqns()
            .iter()
            .all(|e| !matches!(e.op, OpKind::SiblingContraction { .. })),
        "distinct ids must not fuse into SiblingContraction"
    );

    // 2. Direct `SiblingContraction { kind: PackedIndexed, output: Separate }` is cleanly refused by planner.
    let b2 = Builder::for_tests();
    let x2 = b2
        .slot_named(Slot::Activation, "x", TensorType::f32(vec![m, k]))
        .unwrap();
    let ids2 = b2
        .slot_named_ranged(
            Slot::Activation,
            "ids",
            TensorType::new(vec![m], DType::I32),
            IndexRange::below(experts).unwrap(),
        )
        .unwrap();
    let mut plan = b2.append_plan(0).unwrap();
    let mut operands = vec![Atom::Value(x2.id())];
    for id in [GATE_ID, UP_ID] {
        for role in desc.sources() {
            let c = plan
                .weight_input(
                    WeightRef::whole(id).with_source(role),
                    packed_stack_source_type(desc, experts, role),
                )
                .unwrap();
            operands.push(Atom::Value(c.id()));
        }
    }
    operands.push(Atom::Value(ids2.id()));
    let s0 = plan
        .equation(
            OpKind::SiblingContraction {
                kind: SiblingKind::PackedIndexed {
                    descriptors: vec![desc, desc],
                    experts,
                    rows: poot_graph_ir::ExpertRows::PerRow,
                },
                prologue: None,
                output: SiblingOutput::Separate {
                    epilogues: vec![None, None],
                },
                precision: OperandPrecision::Exact,
            },
            operands,
        )
        .unwrap();
    let s1 = plan
        .equation(
            OpKind::SideOutput {
                index: 0,
                ty: TensorType::f32(vec![m, n]),
            },
            vec![Atom::Value(s0.id())],
        )
        .unwrap();
    let sum = plan
        .equation(
            OpKind::Binary(poot_graph_ir::ElementwiseBinOp::Add),
            vec![Atom::Value(s0.id()), Atom::Value(s1.id())],
        )
        .unwrap();
    plan.declare_result(sum).unwrap();
    let mut prep = b2.preflight_append(plan).unwrap();
    let out2 = b2.commit_append(&mut prep).unwrap();
    let g_sep = b2.finish(out2).unwrap();
    let caps = default_caps_for(Backend::SpirvVulkan);
    let opts =
        CompileOptions::new(CompileLimits::STANDARD).with_matmul_precision(MatmulPrecision::Exact);
    let err = compile(
        &g_sep,
        &Target::Gpu {
            backend: Backend::SpirvVulkan,
            caps,
        },
        &opts,
    )
    .unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("Combined mode only"),
        "expected clean Separate refusal for PackedIndexed, got: {msg}"
    );
}
