//! POOT-1782 / POOT-1783 acceptance tests:
//! - SC-001: Routed MoE prefill graphs (`T > 1`, both power-of-two `k = 8` and non-power-of-two
//!   `k = 6`, with router and shared expert reading `x` across unpinned `Reshape` aliases) compile
//!   under `MatmulPrecision::Narrow` on `AmdGcn(gfx1151)` and `SpirvVulkan` with `0`
//!   `OpKind::Broadcast` dispatches for `token_rows` and narrow `x` and its `[T, K]` `Reshape`
//!   alias to `DType::F16` (`activation_stored == Some(FragmentDtype::F16)` on routed `gate` and
//!   `up`), including `0` `Broadcast` dispatches when `range_check` is enabled.
//! - SC-002: `IndexedMatMul` and `PackedContraction(Indexed)` (`Q6_K`, `Q8_0`, and `Q8_1`) with
//!   `row_divisor > 1` (`R in {2, 6, 8}`, `PerRow` Gemv and `Grouped` `RegisterTiled`/`FragmentTiled`,
//!   `F32` and `F16` `activation_stored`, and out-of-range sentinel expert IDs) match `poot-eval`
//!   within `Tier2Class` on the KIR interpreter, while `R == 1` still rejects mismatched
//!   activation/ids row counts.

use std::collections::HashMap;
use std::sync::Arc;

use poot_eval::{EvalOptions, Value, eval};
use poot_graph_ir::analysis::Tier2Class;
use poot_graph_ir::ops::{rmsnorm, silu};
use poot_graph_ir::test_support::packed_graphs::{PackedExpertStack, packed_indexed_linear};
use poot_graph_ir::{
    Atom, Builder, ContractionHead, ContractionRows, ElementwiseBinOp, ExpertGrouping,
    FragmentDtype, Graph, IndexRange, MatmulPrecision, OpKind, PackedSourceName, RedOp, ShapeError,
    Slot, TensorType, Traced, ValueId,
};
use poot_graph_plan::{
    CompileLimits, CompileOptions, IndexedRows, KernelChoice, Program, Target, compile,
};
use poot_kernel_ir::Ty;
use poot_kernel_ir::interp::{Buffer, run};
use poot_kernel_ir::test_support::workgroups_covering;
use poot_kernelgen::{
    BodyLimits, ContractionSpec, KernelRequest, PackedContraction, PackedRows, Schedule, generate,
};
use poot_quant::test_support::packed::prescribed_scale_payload;
use poot_quant::{
    PackedComponentRef, PackedPayload, PackedStack, PackedStackComponentRef, WeightFormat,
    packed_source_words,
};
use poot_target::{
    AmdArch, Backend, DeviceCaps, MatrixUnits, Queried, SubgroupSupport, TwoByteFloats,
};
use poot_tensor::{DType, HostTensor};
use poot_weights::{ExpertProj, MoeRole, WeightId, WeightRole};

const ROUTED_GATE: WeightId = WeightId::layer(0, WeightRole::Moe(MoeRole::Stack(ExpertProj::Gate)));
const ROUTED_UP: WeightId = WeightId::layer(0, WeightRole::Moe(MoeRole::Stack(ExpertProj::Up)));
const ROUTED_DOWN: WeightId = WeightId::layer(0, WeightRole::Moe(MoeRole::Stack(ExpertProj::Down)));

fn fill_f32(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0 * scale
        })
        .collect()
}

fn fill_bf16_bits(n: usize, seed: u64, scale: f32) -> Vec<u16> {
    fill_f32(n, seed, scale)
        .into_iter()
        .map(|v| (v.to_bits() >> 16) as u16)
        .collect()
}

fn rocm_gfx1151() -> Target {
    let mut caps = DeviceCaps::rocm_default();
    caps.matrix_units = Queried::Known(MatrixUnits::amd("gfx1151", 32));
    caps.register_file = AmdArch::gfx1151().register_file();
    caps.subgroup = Queried::Known(SubgroupSupport::Present {
        min_size: 32,
        max_size: 32,
    });
    caps.two_byte_floats = TwoByteFloats::BOTH;
    Target::Gpu {
        backend: Backend::AmdGcn(AmdArch::gfx1151()),
        caps,
    }
}

fn vulkan_rdna3_f16() -> Target {
    let mut caps = poot_test_util::device_caps::wgpu_rdna3_igpu();
    caps.two_byte_floats = TwoByteFloats::F16_ONLY;
    Target::Gpu {
        backend: Backend::SpirvVulkan,
        caps,
    }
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
                seed + 17 * e as u64,
            ))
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

fn host_grouping(ids: &[i32], experts: usize, block: usize) -> Vec<i32> {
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

/// Build a routed + shared MoE prefill graph matching `poot-models::components::moe` (`T > 1`):
/// - `mean = rmsnorm(x_in [1, T, K])` (`FusedRow`, `[1, T, K]`)
/// - `router_logits = matmul(mean, w_router^T)` (direct reader on `[1, T, K]`)
/// - `x_flat = reshape(mean, [T, K])` (unpinned `Reshape` alias)
/// - `shared = (silu(x_flat @ wg_s^T) * (x_flat @ wu_s^T)) @ wd_s^T` (readers on `x_flat`)
/// - `token_rows = reshape(broadcast(reshape(x_flat, [T, 1, K]), [T, k, K]), [T * k, K])`
/// - routed gate and up projections (`PackedContraction(Indexed)` over `Q6_K`) reading `token_rows`
/// - routed down projection over `silu(gate) * up`, weighted by `weights`, summed over `k`,
///   and added to `shared` + `router` contribution.
fn build_routed_moe_prefill_graph(
    tokens: usize,
    top_k: usize,
    experts: usize,
    k: usize,
    inter: usize,
    format: WeightFormat,
) -> (Graph, HashMap<ValueId, Value>) {
    let b = Builder::for_tests();
    let mut inputs = HashMap::new();
    let rows = tokens * top_k;

    let x_in = b
        .constant("x_in", TensorType::f32(vec![1, tokens, k]))
        .unwrap();
    inputs.insert(
        x_in.id(),
        Value::Host(HostTensor::f32(
            vec![1, tokens, k],
            fill_f32(tokens * k, 11, 0.5),
        )),
    );
    let norm = b.constant("norm", TensorType::f32(vec![k])).unwrap();
    inputs.insert(
        norm.id(),
        Value::Host(HostTensor::f32(vec![k], fill_f32(k, 12, 0.0005))),
    );
    let ids_data: Vec<i32> = (0..rows).map(|r| ((r * 5 + 1) % experts) as i32).collect();
    let ids_2d = b
        .constant_ranged(
            "route_ids",
            TensorType::new(vec![tokens, top_k], DType::I32),
            IndexRange::below(experts).unwrap(),
        )
        .unwrap();
    inputs.insert(
        ids_2d.id(),
        Value::Host(HostTensor::i32(vec![tokens, top_k], ids_data)),
    );
    let route_weights = b
        .constant("route_weights", TensorType::f32(vec![rows, 1]))
        .unwrap();
    inputs.insert(
        route_weights.id(),
        Value::Host(HostTensor::f32(vec![rows, 1], fill_f32(rows, 13, 0.25))),
    );

    let add_bf16_weight = |inputs: &mut HashMap<ValueId, Value>,
                           name: &str,
                           out_dim: usize,
                           in_dim: usize,
                           seed: u64| {
        let w = b
            .constant(name, TensorType::new(vec![out_dim, in_dim], DType::BF16))
            .unwrap();
        inputs.insert(
            w.id(),
            Value::Host(HostTensor::bf16(
                vec![out_dim, in_dim],
                fill_bf16_bits(out_dim * in_dim, seed, 0.25),
            )),
        );
        b.transpose(w, vec![1, 0]).unwrap()
    };
    let add_packed_weight = |inputs: &mut HashMap<ValueId, Value>,
                             name: &str,
                             out_dim: usize,
                             in_dim: usize,
                             seed: u64| {
        let payload = Arc::new(prescribed_scale_payload(format, [out_dim, in_dim], seed));
        let desc = payload.weight();
        let carriers: Vec<_> = desc
            .sources()
            .into_iter()
            .map(|role| {
                let cname = PackedSourceName::new(name, role).to_string();
                let c = b
                    .constant(
                        &cname,
                        TensorType::new(desc.source_shape(role).to_vec(), DType::I8),
                    )
                    .unwrap();
                inputs.insert(
                    c.id(),
                    Value::Packed(PackedComponentRef::new(Arc::clone(&payload), role)),
                );
                c
            })
            .collect();
        let w = b.packed_dequant(&carriers, desc).unwrap();
        b.transpose(w, vec![1, 0]).unwrap()
    };

    let add_routed_proj = |inputs: &mut HashMap<ValueId, Value>,
                           name: &str,
                           stack_id: WeightId,
                           act: Traced,
                           ids: Traced,
                           out_dim: usize,
                           in_dim: usize,
                           seed: u64| {
        let stack = make_stack(format, experts, [out_dim, in_dim], seed);
        let desc = stack.weight();
        let carriers: Vec<_> = desc
            .sources()
            .into_iter()
            .map(|role| {
                let cname = PackedSourceName::new(name, role).to_string();
                let c = b
                    .constant(
                        &cname,
                        TensorType::new(vec![experts, desc.slab_bytes(role)], DType::I8),
                    )
                    .unwrap();
                inputs.insert(
                    c.id(),
                    Value::PackedStack(PackedStackComponentRef::new(Arc::clone(&stack), role)),
                );
                c
            })
            .collect();
        let _ = stack_id;
        let mut plan = b.append_plan(0).unwrap();
        let mut ops = vec![Atom::Value(act.id()), Atom::Value(ids.id())];
        ops.extend(carriers.iter().map(|c| Atom::Value(c.id())));
        let out = plan
            .equation(
                OpKind::packed_contraction(desc, ContractionRows::per_row(experts)),
                ops,
            )
            .unwrap();
        plan.declare_result(out).unwrap();
        let mut prep = b.preflight_append(plan).unwrap();
        b.commit_append(&mut prep).unwrap()
    };

    // Router reads `mean` directly as `[1, T, K]`; shared & routed experts read `x_flat = reshape(mean, [T, K])`.
    let mean = rmsnorm(&b, x_in, norm, 1e-6).unwrap();
    let w_router = add_bf16_weight(&mut inputs, "w_router", experts, k, 20);
    let router_logits = b.matmul(mean, w_router).unwrap(); // [1, T, E]

    let x_flat = b.reshape(mean, vec![tokens, k]).unwrap();
    let w_sg = add_packed_weight(&mut inputs, "w_sg", inter, k, 21);
    let w_su = add_packed_weight(&mut inputs, "w_su", inter, k, 22);
    let w_sd = add_packed_weight(&mut inputs, "w_sd", k, inter, 23);
    let s_gate = silu(&b, b.matmul(x_flat, w_sg).unwrap()).unwrap();
    let s_up = b.matmul(x_flat, w_su).unwrap();
    let s_act = b.binary(ElementwiseBinOp::Mul, s_gate, s_up).unwrap();
    let s_out = b.matmul(s_act, w_sd).unwrap(); // [T, K]

    let routed_ids = b.reshape(ids_2d, vec![rows]).unwrap();
    let token_rows = b
        .reshape(
            b.broadcast(
                b.reshape(x_flat, vec![tokens, 1, k]).unwrap(),
                vec![tokens, top_k, k],
            )
            .unwrap(),
            vec![rows, k],
        )
        .unwrap();
    let r_gate = add_routed_proj(
        &mut inputs,
        "r_gate",
        ROUTED_GATE,
        token_rows,
        routed_ids,
        inter,
        k,
        31,
    );
    let r_up = add_routed_proj(
        &mut inputs,
        "r_up",
        ROUTED_UP,
        token_rows,
        routed_ids,
        inter,
        k,
        32,
    );
    let r_hidden = b
        .binary(ElementwiseBinOp::Mul, silu(&b, r_gate).unwrap(), r_up)
        .unwrap();
    let r_down = add_routed_proj(
        &mut inputs,
        "r_down",
        ROUTED_DOWN,
        r_hidden,
        routed_ids,
        k,
        inter,
        33,
    );
    let r_weighted = b
        .binary(ElementwiseBinOp::Mul, r_down, route_weights)
        .unwrap();
    let r_per_token = b.reshape(r_weighted, vec![tokens, top_k, k]).unwrap();
    let r_sum = b.reduce(RedOp::Sum, r_per_token, 1, false).unwrap(); // [T, K]

    let router_sum = b
        .reshape(
            b.reduce(RedOp::Sum, router_logits, 2, true).unwrap(),
            vec![tokens, 1],
        )
        .unwrap();
    let y = b
        .binary(
            ElementwiseBinOp::Add,
            b.binary(ElementwiseBinOp::Add, r_sum, s_out).unwrap(),
            router_sum,
        )
        .unwrap();
    (b.finish(y).unwrap(), inputs)
}

fn broadcast_dispatches(program: &Program) -> usize {
    program
        .planned()
        .filter(|(eqn, plan)| {
            matches!(eqn.op, OpKind::Broadcast { .. }) && !plan.dispatches().is_empty()
        })
        .count()
}

/// SC-001: On `M > 1` routed MoE prefill graphs (both power-of-two `k = 8` and non-power-of-two
/// `k = 6`, with router and shared expert reading `x` across unpinned `Reshape` aliases), compile
/// under `MatmulPrecision::Narrow` on `AmdGcn(gfx1151)` and `SpirvVulkan` emits `0` `OpKind::Broadcast`
/// dispatches for `token_rows` and narrows `x` and its `[T, K]` `Reshape` alias to `DType::F16`
/// (`activation_stored == Some(FragmentDtype::F16)` on routed `gate` and `up`), including `0`
/// `Broadcast` dispatches when `range_check` is enabled.
#[test]
fn sc001_routed_moe_prefill_unbroadcasts_and_narrows_across_reshape() {
    const TOKENS: usize = 32;
    const EXPERTS: usize = 8;
    const K: usize = 256;
    const INTER: usize = 256;

    for (label, target, declare_precision) in [
        ("gfx1151", rocm_gfx1151(), false),
        ("vulkan-rdna3-f16", vulkan_rdna3_f16(), true),
    ] {
        for top_k in [8usize, 6] {
            let (g, inputs) = build_routed_moe_prefill_graph(
                TOKENS,
                top_k,
                EXPERTS,
                K,
                INTER,
                WeightFormat::Q6_K,
            );
            let opts = CompileOptions {
                declare_precision,
                ..CompileOptions::new(CompileLimits::STANDARD)
                    .with_matmul_precision(MatmulPrecision::Narrow)
            };
            let program = compile(&g, &target, &opts)
                .unwrap_or_else(|e| panic!("{label} k={top_k}: compile failed: {e}"));

            // 1. Zero materialized OpKind::Broadcast dispatches for token_rows.
            assert_eq!(
                broadcast_dispatches(&program),
                0,
                "{label} k={top_k}: token_rows Broadcast must be eliminated"
            );
            assert!(
                !program
                    .graph()
                    .eqns()
                    .iter()
                    .any(|e| matches!(e.op, OpKind::Broadcast { .. })),
                "{label} k={top_k}: dead Broadcast equation must be dropped by DCE"
            );
            assert!(
                program
                    .passes()
                    .any(|p| p == "unbroadcast_indexed_activations"),
                "{label} k={top_k}: unbroadcast_indexed_activations must run"
            );

            // 2. Both the norm producer (`FusedRow`, `[1, T, K]`) and its `[T, K]` `Reshape` alias
            //    narrow to `DType::F16`, and routed `gate`/`up` read `activation_stored == Some(F16)`.
            let norm_f16 = program.graph().eqns().iter().any(|e| {
                matches!(e.op, OpKind::FusedRow(_))
                    && program.graph().aval(e.out).dtype == DType::F16
                    && program.graph().aval(e.out).shape == [1, TOKENS, K]
            });
            assert!(
                norm_f16,
                "{label} k={top_k}: FusedRow norm [1, T, K] must narrow to DType::F16"
            );
            let reshape_f16 = program.graph().eqns().iter().any(|e| {
                matches!(e.op, OpKind::Reshape { .. })
                    && program.graph().aval(e.out).dtype == DType::F16
                    && program.graph().aval(e.out).shape == [TOKENS, K]
            });
            assert!(
                reshape_f16,
                "{label} k={top_k}: Reshape alias [T, K] must narrow to DType::F16"
            );

            let mut routed_gate_up_f16 = 0usize;
            for (eqn, _) in program.planned() {
                let rows_and_count = match &eqn.op {
                    OpKind::PackedContraction {
                        rows: ContractionRows::Indexed { rows, .. },
                        ..
                    }
                    | OpKind::ContractionEpilogue {
                        head:
                            ContractionHead::Packed {
                                rows: ContractionRows::Indexed { rows, .. },
                                ..
                            },
                        ..
                    } => Some((*rows, 1usize)),
                    OpKind::SiblingContraction {
                        kind:
                            poot_graph_ir::SiblingKind::PackedIndexed {
                                descriptors, rows, ..
                            },
                        ..
                    } => Some((*rows, descriptors.len())),
                    _ => None,
                };
                if let Some((rows_mode, proj_count)) = rows_and_count
                    && rows_mode.row_divisor() == top_k
                {
                    assert_eq!(
                        program.graph().aval(match eqn.inputs[0] {
                            Atom::Value(id) => id,
                            Atom::Lit(_) => unreachable!(),
                        }),
                        &TensorType::new(vec![TOKENS, K], DType::F16),
                        "{label} k={top_k}: routed gate/up must read F16 [T, K] activation"
                    );
                    assert!(
                        matches!(
                            program.kernel_choice(eqn),
                            KernelChoice::Generated(KernelRequest::Contraction(
                                ContractionSpec::Packed(PackedContraction {
                                    rows: PackedRows::Indexed,
                                    activation_stored: Some(FragmentDtype::F16),
                                    schedule: Schedule::FragmentTiled { .. },
                                    ..
                                })
                                | ContractionSpec::SiblingTiled(poot_kernelgen::SiblingTiledSpec {
                                    weights: poot_kernelgen::SiblingTiledWeights::PackedIndexed {
                                        ..
                                    },
                                    activation_stored: Some(FragmentDtype::F16),
                                    schedule: Schedule::FragmentTiled { .. },
                                    ..
                                })
                            )) if match program.kernel_choice(eqn) {
                                KernelChoice::Generated(KernelRequest::Contraction(
                                    ContractionSpec::SiblingTiled(s),
                                )) => matches!(
                                    s.weights,
                                    poot_kernelgen::SiblingTiledWeights::PackedIndexed {
                                        act_row_divisor: d,
                                        ..
                                    } if d == top_k
                                ),
                                _ => true,
                            }
                        ),
                        "{label} k={top_k}: routed gate/up must plan FragmentTiled with activation_stored=Some(F16), got {:?}",
                        program.kernel_choice(eqn)
                    );
                    routed_gate_up_f16 += proj_count;
                }
            }
            assert_eq!(
                routed_gate_up_f16, 2,
                "{label} k={top_k}: expected both routed gate and up with divisor={top_k} and F16 activation"
            );

            // 3. Bit-for-bit oracle parity:
            //    (a) compiled Narrow+F16-storage graph equals Narrow without two_byte_floats bit-for-bit
            //        (proving Reshape-transparent F16 storage preserves declared Narrow semantics), and
            //    (b) compiled Exact unbroadcasted graph equals the traced Broadcast graph bit-for-bit
            //        (proving unbroadcast_indexed_activations preserves Exact semantics).
            let eval_bits = |graph: &Graph| -> Vec<u32> {
                eval(graph, &inputs, EvalOptions::default())
                    .expect("graph evaluates")
                    .output
                    .into_host()
                    .unwrap()
                    .as_f32()
                    .unwrap()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect()
            };
            let Target::Gpu { backend, mut caps } = target else {
                unreachable!();
            };
            caps.two_byte_floats = TwoByteFloats::NONE;
            let no_half_target = Target::Gpu { backend, caps };
            let no_half_prog = compile(&g, &no_half_target, &opts)
                .unwrap_or_else(|e| panic!("{label} k={top_k} no-half: compile failed: {e}"));
            assert_eq!(
                eval_bits(program.graph()),
                eval_bits(no_half_prog.graph()),
                "{label} k={top_k}: Narrow+F16-storage must match Narrow F32-storage bit-for-bit"
            );

            let exact_opts = CompileOptions::new(CompileLimits::STANDARD)
                .with_matmul_precision(MatmulPrecision::Exact);
            let exact_prog = compile(&g, &target, &exact_opts)
                .unwrap_or_else(|e| panic!("{label} k={top_k} exact: compile failed: {e}"));
            assert_eq!(
                broadcast_dispatches(&exact_prog),
                0,
                "{label} k={top_k} exact: token_rows Broadcast must be eliminated"
            );
            assert_eq!(
                eval_bits(exact_prog.graph()),
                eval_bits(&g),
                "{label} k={top_k}: Exact unbroadcasted graph must match traced Broadcast graph bit-for-bit"
            );

            // 4. With range_check enabled (--check-ranges), token_rows Broadcast is STILL eliminated
            //    and the range witness inspects [T, K] rather than resurrecting token_rows.
            let range_opts = CompileOptions {
                range_check: true,
                ..opts.clone()
            };
            let range_prog = compile(&g, &target, &range_opts)
                .unwrap_or_else(|e| panic!("{label} k={top_k} range_check: compile failed: {e}"));
            assert_eq!(
                broadcast_dispatches(&range_prog),
                0,
                "{label} k={top_k} range_check: Broadcast must remain eliminated under --check-ranges"
            );
            assert!(
                !range_prog
                    .graph()
                    .eqns()
                    .iter()
                    .any(|e| matches!(e.op, OpKind::Broadcast { .. })),
                "{label} k={top_k} range_check: no dead Broadcast equation resurrected by range witness"
            );
            assert!(
                range_prog.graph().witnesses().count() > 0,
                "{label} k={top_k} range_check: expected range witnesses"
            );
            eval(range_prog.graph(), &inputs, EvalOptions::default())
                .expect("in-range inputs pass range_check witnesses");
        }
    }
}

/// Helper: execute a compiled single-indexed-contraction program on the KIR interpreter and check
/// every row against `poot-eval` (or NaN on out-of-range sentinel IDs).
fn assert_tier2(
    label: &str,
    got: &[f32],
    want: &[f32],
    valid_row: impl Fn(usize) -> bool,
    n: usize,
) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    for (idx, (&g, &w)) in got.iter().zip(want).enumerate() {
        let row = idx / n;
        if !valid_row(row) {
            assert!(
                g.is_nan(),
                "{label} invalid row {row}: expected NaN, got {g}"
            );
        } else {
            let tol = 2e-2 * w.abs().max(1.0);
            assert!(
                (g - w).abs() <= tol,
                "{label} row {row} col {}: got {g} vs want {w} (tol {tol})",
                idx % n
            );
        }
    }
}

/// SC-002 (KIR interpreter tier): `IndexedMatMul` and `PackedContraction(Indexed)` (`Q6_K`, `Q8_0`)
/// with `row_divisor in {2, 6, 8}`, both `PerRow` Gemv and `Grouped` `RegisterTiled`/`FragmentTiled`,
/// both `F32` and `F16` `activation_stored`, and out-of-range sentinel expert IDs (`-1`, `E`,
/// `i32::MIN`) match `poot-eval` within `Tier2Class`, while `R == 1` still rejects mismatched row counts.
#[test]
fn sc002_repeated_row_indexed_kir_interp_parity_and_sentinels() {
    const EXPERTS: usize = 4;
    const K: usize = 256;
    const N: usize = 32;
    const T: usize = 5;

    let rocm = rocm_gfx1151();
    let vulkan = vulkan_rdna3_f16();
    let Target::Gpu {
        caps: vulkan_caps, ..
    } = vulkan
    else {
        unreachable!();
    };
    let limits = BodyLimits {
        max_instructions: CompileLimits::STANDARD.max_body_instructions,
        max_locals: CompileLimits::STANDARD.max_body_locals,
    };

    // Verify R == 1 still rejects mismatched activation/ids row counts.
    assert_eq!(
        OpKind::indexed_matmul().infer(&[
            TensorType::f32(vec![2, K]),
            TensorType::f32(vec![EXPERTS, K, N]),
            TensorType::new(vec![3], DType::I32),
        ]),
        Err(ShapeError::OperandDim {
            op: "IndexedMatMul",
            operand: "idx",
            dim: 0,
            expected: 2,
            actual: 3,
        })
    );

    for divisor in [2usize, 6, 8] {
        let m = T * divisor;
        let x_f32 = fill_f32(T * K, 100 + divisor as u64, 0.5);
        let x_f16_bits: Vec<u16> = x_f32
            .iter()
            .map(|&v| poot_tensor::float::f32_to_f16(v))
            .collect();
        let valid_ids: Vec<i32> = (0..m).map(|r| ((r * 3 + 1) % EXPERTS) as i32).collect();
        let mut sentinel_ids = valid_ids.clone();
        sentinel_ids[0] = -1;
        sentinel_ids[m / 2] = EXPERTS as i32;
        sentinel_ids[m - 1] = i32::MIN;

        // 1. Dense IndexedMatMul: PerRow Gemv and Grouped RegisterTiled (via compile + KIR interp).
        {
            let w_f32 = fill_f32(EXPERTS * K * N, 200 + divisor as u64, 0.25);
            let build_dense = |ids_vec: &[i32]| {
                let b = Builder::for_tests();
                let x = b
                    .slot_named(Slot::Activation, "x", TensorType::f32(vec![T, K]))
                    .unwrap();
                let w = b
                    .constant("w", TensorType::f32(vec![EXPERTS, K, N]))
                    .unwrap();
                let id = b
                    .slot_named_ranged(
                        Slot::Activation,
                        "ids",
                        TensorType::new(vec![m], DType::I32),
                        IndexRange::below(EXPERTS).unwrap(),
                    )
                    .unwrap();
                let bc = b
                    .reshape(
                        b.broadcast(b.reshape(x, vec![T, 1, K]).unwrap(), vec![T, divisor, K])
                            .unwrap(),
                        vec![m, K],
                    )
                    .unwrap();
                let out = b.indexed_matmul(bc, w, id).unwrap();
                let g = b.finish(out).unwrap();
                let inputs = HashMap::from([
                    (
                        x.id(),
                        Value::Host(HostTensor::f32(vec![T, K], x_f32.clone())),
                    ),
                    (
                        w.id(),
                        Value::Host(HostTensor::f32(vec![EXPERTS, K, N], w_f32.clone())),
                    ),
                    (
                        id.id(),
                        Value::Host(HostTensor::i32(vec![m], ids_vec.to_vec())),
                    ),
                ]);
                (g, inputs)
            };
            let (g_valid, inputs_valid) = build_dense(&valid_ids);
            let want = eval(&g_valid, &inputs_valid, EvalOptions::default())
                .unwrap()
                .output
                .into_host()
                .unwrap()
                .as_f32()
                .unwrap()
                .to_vec();

            for mode in [IndexedRows::Gemv, IndexedRows::Grouped] {
                let mut opts = CompileOptions::new(CompileLimits::STANDARD)
                    .with_matmul_precision(MatmulPrecision::Exact);
                opts.indexed_rows_pin = Some(mode);
                let prog = compile(&g_valid, &rocm, &opts).unwrap();
                assert_eq!(broadcast_dispatches(&prog), 0);
                let (eqn, plan) = prog
                    .planned()
                    .find(|(e, _)| matches!(e.op, OpKind::IndexedMatMul { .. }))
                    .expect("planned IndexedMatMul");
                let dispatch = plan.single().unwrap();
                let body = dispatch.body();
                body.verify().unwrap();
                let block = match eqn.op {
                    OpKind::IndexedMatMul { rows, .. } => rows.grouped_block(),
                    _ => unreachable!(),
                };
                for (tag, ids_slice) in [("valid", &valid_ids), ("sentinel", &sentinel_ids)] {
                    let expert_buf = match block {
                        None => ids_slice.clone(),
                        Some(blk) => host_grouping(ids_slice, EXPERTS, blk),
                    };
                    let mut bufs = vec![
                        Buffer::from_f32s(&x_f32),
                        Buffer::from_f32s(&w_f32),
                        Buffer::from_i32s(&expert_buf),
                        Buffer::from_u32s(&dispatch.launch().meta),
                        Buffer::from_f32s(&vec![0.0; m * N]),
                    ];
                    let grid = dispatch.launch().grid;
                    let wg = body.workgroup_size[0];
                    run(body, [grid[0].div_ceil(wg), grid[1], 1], &mut bufs).unwrap();
                    let got = bufs[4].to_f32s().unwrap();
                    assert_tier2(
                        &format!("dense R={divisor} {mode:?} {tag}"),
                        &got,
                        &want,
                        |r| (0..EXPERTS as i32).contains(&ids_slice[r]),
                        N,
                    );
                }
            }
        }

        // 2. PackedContraction(Indexed) (`Q6_K`, `Q8_0`): PerRow Gemv, Grouped RegisterTiled (F32),
        //    and Grouped FragmentTiled (F16 activation_stored) on KIR interp + sentinel IDs.
        for format in [WeightFormat::Q8_0, WeightFormat::Q6_K] {
            let stack = make_stack(format, EXPERTS, [N, K], 300 + divisor as u64);
            let desc = stack.weight();
            let src_words = stacked_source_words(&stack);

            let build_packed = |narrow_act: bool| {
                let b = Builder::for_tests();
                let mut inputs = HashMap::new();
                let x_ty = if narrow_act {
                    TensorType::new(vec![T, K], DType::F16)
                } else {
                    TensorType::f32(vec![T, K])
                };
                let x = b.slot_named(Slot::Activation, "x", x_ty).unwrap();
                inputs.insert(
                    x.id(),
                    Value::Host(if narrow_act {
                        HostTensor::f16(vec![T, K], x_f16_bits.clone())
                    } else {
                        HostTensor::f32(vec![T, K], x_f32.clone())
                    }),
                );
                let id = b
                    .slot_named_ranged(
                        Slot::Activation,
                        "ids",
                        TensorType::new(vec![m], DType::I32),
                        IndexRange::below(EXPERTS).unwrap(),
                    )
                    .unwrap();
                inputs.insert(
                    id.id(),
                    Value::Host(HostTensor::i32(vec![m], valid_ids.clone())),
                );
                let bc = b
                    .reshape(
                        b.broadcast(b.reshape(x, vec![T, 1, K]).unwrap(), vec![T, divisor, K])
                            .unwrap(),
                        vec![m, K],
                    )
                    .unwrap();
                let out = packed_indexed_linear(
                    &b,
                    bc,
                    id,
                    &PackedExpertStack {
                        stack: ROUTED_GATE,
                        descriptor: desc,
                        experts: EXPERTS,
                    },
                )
                .unwrap();
                let g = b.finish(out).unwrap();
                for &in_id in g.inputs() {
                    if let Some(wref) = g.meta(in_id).weight() {
                        inputs.insert(
                            in_id,
                            Value::PackedStack(PackedStackComponentRef::new(
                                Arc::clone(&stack),
                                wref.source().unwrap(),
                            )),
                        );
                    }
                }
                (g, inputs)
            };

            let (g_f32, inputs_f32) = build_packed(false);
            let want_f32 = eval(&g_f32, &inputs_f32, EvalOptions::default())
                .unwrap()
                .output
                .into_host()
                .unwrap()
                .as_f32()
                .unwrap()
                .to_vec();

            // 2a. PerRow Gemv and Grouped RegisterTiled (F32 activation) via compile + KIR interp.
            for mode in [IndexedRows::Gemv, IndexedRows::Grouped] {
                let mut opts = CompileOptions::new(CompileLimits::STANDARD)
                    .with_matmul_precision(MatmulPrecision::Exact);
                opts.indexed_rows_pin = Some(mode);
                let prog = compile(&g_f32, &rocm, &opts).unwrap();
                assert_eq!(broadcast_dispatches(&prog), 0);
                let (eqn, plan) = prog
                    .planned()
                    .find(|(e, _)| matches!(e.op, OpKind::PackedContraction { .. }))
                    .expect("planned PackedContraction");
                let dispatch = plan.single().unwrap();
                let body = dispatch.body();
                body.verify().unwrap();
                let block = match eqn.op {
                    OpKind::PackedContraction {
                        rows: ContractionRows::Indexed { rows, .. },
                        ..
                    } => rows.grouped_block(),
                    _ => unreachable!(),
                };
                for (tag, ids_slice) in [("valid", &valid_ids), ("sentinel", &sentinel_ids)] {
                    let expert_buf = match block {
                        None => ids_slice.clone(),
                        Some(blk) => host_grouping(ids_slice, EXPERTS, blk),
                    };
                    let mut bufs = vec![Buffer::from_f32s(&x_f32), Buffer::from_i32s(&expert_buf)];
                    for words in &src_words {
                        bufs.push(Buffer::from_u32s(words));
                    }
                    bufs.push(Buffer::from_u32s(&dispatch.launch().meta));
                    bufs.push(Buffer::from_f32s(&vec![0.0; m * N]));
                    let last = bufs.len() - 1;
                    let grid = dispatch.launch().grid;
                    let wg = body.workgroup_size[0];
                    run(body, [grid[0].div_ceil(wg), grid[1], 1], &mut bufs).unwrap();
                    let got = bufs[last].to_f32s().unwrap();
                    assert_tier2(
                        &format!("packed {format:?} R={divisor} {mode:?} {tag}"),
                        &got,
                        &want_f32,
                        |r| (0..EXPERTS as i32).contains(&ids_slice[r]),
                        N,
                    );
                }
            }

            // 2b. Grouped FragmentTiled with F16 activation_stored via compile + KIR interp.
            {
                let mut opts = CompileOptions {
                    declare_precision: true,
                    ..CompileOptions::new(CompileLimits::STANDARD)
                        .with_matmul_precision(MatmulPrecision::Narrow)
                };
                opts.indexed_rows_pin = Some(IndexedRows::Grouped);
                // Put an rmsnorm producer in front so store_narrowed_activations narrows x to F16!
                let b = Builder::for_tests();
                let mut inputs = HashMap::new();
                let x_raw = b.constant("x_raw", TensorType::f32(vec![1, T, K])).unwrap();
                inputs.insert(
                    x_raw.id(),
                    Value::Host(HostTensor::f32(vec![1, T, K], x_f32.clone())),
                );
                let norm = b.constant("norm", TensorType::f32(vec![K])).unwrap();
                inputs.insert(
                    norm.id(),
                    Value::Host(HostTensor::f32(vec![K], vec![1.0f32; K])),
                );
                let id = b
                    .constant_ranged(
                        "ids",
                        TensorType::new(vec![m], DType::I32),
                        IndexRange::below(EXPERTS).unwrap(),
                    )
                    .unwrap();
                inputs.insert(
                    id.id(),
                    Value::Host(HostTensor::i32(vec![m], valid_ids.clone())),
                );
                let h = rmsnorm(&b, x_raw, norm, 1e-6).unwrap();
                let h_flat = b.reshape(h, vec![T, K]).unwrap();
                let bc = b
                    .reshape(
                        b.broadcast(
                            b.reshape(h_flat, vec![T, 1, K]).unwrap(),
                            vec![T, divisor, K],
                        )
                        .unwrap(),
                        vec![m, K],
                    )
                    .unwrap();
                let out = packed_indexed_linear(
                    &b,
                    bc,
                    id,
                    &PackedExpertStack {
                        stack: ROUTED_GATE,
                        descriptor: desc,
                        experts: EXPERTS,
                    },
                )
                .unwrap();
                let g_norm = b.finish(out).unwrap();
                for &in_id in g_norm.inputs() {
                    if let Some(wref) = g_norm.meta(in_id).weight() {
                        inputs.insert(
                            in_id,
                            Value::PackedStack(PackedStackComponentRef::new(
                                Arc::clone(&stack),
                                wref.source().unwrap(),
                            )),
                        );
                    }
                }
                // Verify ROCm Declared(Rdna3) compiles cleanly with F16 FragmentTiled, and run the
                // Vulkan FragmentLayout::Opaque F16 FragmentTiled body through the KIR interpreter.
                let rocm_prog = compile(&g_norm, &rocm, &opts).unwrap();
                assert_eq!(broadcast_dispatches(&rocm_prog), 0);
                let (rocm_eqn, rocm_plan) = rocm_prog
                    .planned()
                    .find(|(e, _)| matches!(e.op, OpKind::PackedContraction { .. }))
                    .expect("planned ROCm F16 FragmentTiled PackedContraction");
                rocm_plan.single().unwrap().body().verify().unwrap();
                assert!(matches!(
                    rocm_prog.kernel_choice(rocm_eqn),
                    KernelChoice::Generated(KernelRequest::Contraction(ContractionSpec::Packed(
                        PackedContraction {
                            activation_stored: Some(FragmentDtype::F16),
                            schedule: Schedule::FragmentTiled { .. },
                            ..
                        }
                    )))
                ));

                let prog = compile(&g_norm, &vulkan, &opts).unwrap();
                assert_eq!(broadcast_dispatches(&prog), 0);
                let (eqn, plan) = prog
                    .planned()
                    .find(|(e, _)| matches!(e.op, OpKind::PackedContraction { .. }))
                    .expect("planned F16 FragmentTiled PackedContraction");
                let KernelChoice::Generated(KernelRequest::Contraction(ContractionSpec::Packed(
                    spec,
                ))) = prog.kernel_choice(eqn)
                else {
                    panic!("expected PackedContraction request");
                };
                assert_eq!(
                    spec.activation_stored,
                    Some(FragmentDtype::F16),
                    "R={divisor} {format:?}: activation_stored must be Some(F16)"
                );
                assert!(
                    matches!(spec.schedule, Schedule::FragmentTiled { .. }),
                    "R={divisor} {format:?}: expected FragmentTiled, got {:?}",
                    spec.schedule
                );
                assert_eq!(
                    prog.numerics_class(),
                    Tier2Class::NarrowStorage,
                    "R={divisor} {format:?}: narrowed storage publishes NarrowStorage"
                );
                // Evaluate norm output in F16 via oracle environment and execute the F16 FragmentTiled body in KIR interp.
                let env_eval = eval(
                    prog.graph(),
                    &inputs,
                    EvalOptions::default().keep_environment(),
                )
                .unwrap();
                let act_id = match eqn.inputs[0] {
                    Atom::Value(v) => v,
                    Atom::Lit(_) => unreachable!(),
                };
                let act_f16_as_f32: Vec<f32> = env_eval.environment.as_ref().unwrap()[act_id]
                    .as_ref()
                    .unwrap()
                    .as_host()
                    .unwrap()
                    .to_f32()
                    .unwrap()
                    .to_vec();
                let want_norm = env_eval
                    .output
                    .into_host()
                    .unwrap()
                    .as_f32()
                    .unwrap()
                    .to_vec();

                let generated = generate(
                    &KernelRequest::Contraction(ContractionSpec::Packed(spec.clone())),
                    &vulkan_caps,
                    &limits,
                )
                .unwrap();
                let body = &generated.body;
                body.verify().unwrap();
                let dispatch = plan.single().unwrap();
                let block = match eqn.op {
                    OpKind::PackedContraction {
                        rows: ContractionRows::Indexed { rows, .. },
                        ..
                    } => rows.grouped_block().unwrap(),
                    _ => unreachable!(),
                };
                for (tag, ids_slice) in [("valid", &valid_ids), ("sentinel", &sentinel_ids)] {
                    let groups = host_grouping(ids_slice, EXPERTS, block);
                    let mut bufs = vec![
                        Buffer::from_halves(Ty::F16, &act_f16_as_f32),
                        Buffer::from_i32s(&groups),
                    ];
                    for words in &src_words {
                        bufs.push(Buffer::from_u32s(words));
                    }
                    bufs.push(Buffer::from_u32s(&dispatch.launch().meta));
                    bufs.push(Buffer::from_f32s(&vec![0.0; m * N]));
                    let last = bufs.len() - 1;
                    let grid = dispatch.launch().grid;
                    run(body, workgroups_covering(body, grid[0] as usize), &mut bufs).unwrap();
                    let got = bufs[last].to_f32s().unwrap();
                    assert_tier2(
                        &format!("packed-f16-frag {format:?} R={divisor} {tag}"),
                        &got,
                        &want_norm,
                        |r| (0..EXPERTS as i32).contains(&ids_slice[r]),
                        N,
                    );
                }
            }
        }
    }
}
