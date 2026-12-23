//! SC-002 & SC-003 (POOT-1756): horizontal sibling contraction fusion through the production `compile` pipeline:
//! - Positive fusion and `to_bits` CPU oracle parity for 3-way `q/k/v` (`SiblingOutput::Separate` with `SideOutput`s,
//!   dense `BF16`/`F32` and packed `Q4_K`/`Q8_0`, with and without BF16 biases widened into per-sibling epilogues)
//!   and 2-way SwiGLU / GeGLU / biased SwiGLU (`SiblingOutput::Combined`, `0` `SideOutput`s), plus weight residency
//!   conservation (ADR-0103: zero weight concatenation; every weight constant retains its shape, storage, and bytes).
//! - Metamorphic trace-order invariance across all 6 permutations of `(q, k, v)` and both permutations of `(gate, up)`.
//! - Clean near-miss refusals: intervening DAG dependencies (`A -> mid -> B`), distinct activations, distinct `K`,
//!   incompatible weight formats (`Q4_K` vs `Q6_K`, `BF16` vs `F32`), prefill `M > 1`, and escaping / multi-use
//!   intermediates in `Combined` mode.

use std::collections::HashMap;
use std::sync::Arc;

use poot_eval::{EvalOptions, Value, eval};
use poot_graph_ir::test_support::packed_graphs::packed_linear;
use poot_graph_ir::{
    Builder, ElementwiseBinOp, ElementwiseUnOp, Graph, MatmulPrecision, OpKind, SiblingKind,
    SiblingOutput, Slot, Storage, TensorType, Traced, ValueId, ops,
};
use poot_graph_plan::{CompileLimits, CompileOptions, Plan, Program, Target, compile};
use poot_quant::{
    PackedComponentRef, PackedPayload, PackedWeight, SourceRole, StoredBytes, WeightFormat,
};
use poot_target::{AmdArch, Backend};
use poot_tensor::{DType, HostTensor};
use poot_test_util::device_caps::default_caps_for;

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

fn bf16_words(count: usize, seed: u64, scale: f32) -> Vec<u16> {
    f32_values(count, seed, scale)
        .into_iter()
        .map(poot_tensor::float::f32_to_bf16)
        .collect()
}

fn dense_weight_tensor(shape: [usize; 2], dtype: DType, seed: u64) -> HostTensor {
    let count = shape[0] * shape[1];
    match dtype {
        DType::F32 => HostTensor::f32(shape.to_vec(), f32_values(count, seed, 0.5)),
        DType::BF16 => HostTensor::bf16(shape.to_vec(), bf16_words(count, seed, 0.5)),
        other => panic!("unexpected dense weight dtype {other:?}"),
    }
}

fn hex_bytes(text: &str) -> Vec<u8> {
    (0..text.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&text[i..i + 2], 16).unwrap())
        .collect()
}

fn packed_payload(format: WeightFormat, shape: [usize; 2], seed: u64) -> Arc<PackedPayload> {
    let (base_block, block_elems, header_bytes) = match format {
        WeightFormat::Q8_0 => (
            hex_bytes("04230f9e167c0081016eefe8f408aad58096763bee663bf085c2c81e773207646c57"),
            32usize,
            2usize,
        ),
        WeightFormat::Q4_K => (
            hex_bytes(concat!(
                "451fc9219d1b645efb1d0f891f7c9a3575baad5711b8b0937499e433c92297b3",
                "75d815440095827c5450bb1709de3034def600c254b5c9d329f373a8c85aba7e",
                "e354b9a43dae4cf652843c4f9a82d24f47705a7fd09054d8eb19d3fc8eee07ed",
                "1bce13c0b61a602e2962b5d55aa5f7a312de08a01e726c42af359e0fc5d702ae",
                "dbd3a000d371cb5ca84a616b0201a2ac",
            )),
            256usize,
            4usize,
        ),
        WeightFormat::Q6_K => (
            hex_bytes(concat!(
                "4293ba0b32a291d6db143d29f323d53c314f8968cf76ea446fa012c169ad04a3",
                "b59907cf091577286170d493bec0a383ebeac662b4b4425ea26c6c3e7dac9d55",
                "137c0107d87f14ec47749c4ed8f12633cb5508cd1f648aacc09e3857cb28a01e",
                "8a4758942e6d4a7412b3d5e0d295debababe2a918bf1468a85ea8249d7e8ff23",
                "54dd2c0b4c4883524b6155bdd59bad0b037011bec8b1dca798afd5061caae997",
                "29cb881d7ff762bd76afc455feca077095647b733ccbb555ec8a3f9a98d0ef75",
                "6013767cf76acf8d4403a28f52346e83451f",
            )),
            256usize,
            0usize,
        ),
        other => panic!("unexpected packed test format {other:?}"),
    };
    assert_eq!(shape[1] % block_elems, 0);
    let blocks = shape[0] * (shape[1] / block_elems);
    let mut bytes = Vec::with_capacity(blocks * base_block.len());
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    for _ in 0..blocks {
        if format == WeightFormat::Q6_K {
            // Q6_K stores its f16 scale factor in the last 2 bytes of the 210-byte superblock.
            let payload_len = base_block.len() - 2;
            for &b in &base_block[..payload_len] {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                bytes.push(b ^ (state >> 48) as u8);
            }
            bytes.extend_from_slice(&base_block[payload_len..]);
        } else {
            bytes.extend_from_slice(&base_block[..header_bytes]);
            for &b in &base_block[header_bytes..] {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                bytes.push(b ^ (state >> 48) as u8);
            }
        }
    }
    let descriptor = PackedWeight::try_new(format, shape).unwrap();
    Arc::new(
        PackedPayload::try_new(descriptor, [(SourceRole::Blocks, StoredBytes::from(bytes))])
            .unwrap(),
    )
}

fn reference_backends() -> [Backend; 3] {
    [
        Backend::SpirvVulkan,
        Backend::Nvptx,
        Backend::AmdGcn(AmdArch::gfx1151()),
    ]
}

fn compile_gpu(g: &Graph, backend: Backend) -> Program {
    let target = Target::Gpu {
        backend,
        caps: default_caps_for(backend),
    };
    let options =
        CompileOptions::new(CompileLimits::STANDARD).with_matmul_precision(MatmulPrecision::Exact);
    compile(g, &target, &options).unwrap_or_else(|e| panic!("{backend:?}: compile failed: {e}"))
}

fn launch_count(program: &Program) -> usize {
    program
        .planned()
        .map(|(_, plan)| plan.dispatches().len())
        .sum()
}

fn const_residency_signature(g: &Graph) -> Vec<(Vec<usize>, DType)> {
    let mut sig: Vec<(Vec<usize>, DType)> = g
        .inputs()
        .iter()
        .copied()
        .filter(|&id| g.meta(id).storage == Storage::Const)
        .map(|id| {
            let aval = g.aval(id);
            (aval.shape.clone(), aval.dtype)
        })
        .collect();
    sig.sort_by(|a, b| a.0.cmp(&b.0));
    sig
}

fn eval_bits(label: &str, g: &Graph, inputs: &HashMap<ValueId, Value>) -> Vec<u32> {
    // Filter inputs down to value ids present in `g`'s input list.
    let kept: HashMap<ValueId, Value> = g
        .inputs()
        .iter()
        .copied()
        .filter_map(|id| inputs.get(&id).cloned().map(|v| (id, v)))
        .collect();
    let tensor = eval(g, &kept, EvalOptions::default())
        .unwrap_or_else(|e| panic!("{label}: eval failed: {e}"))
        .output
        .into_host()
        .expect("dense host tensor");
    tensor
        .as_f32()
        .unwrap()
        .iter()
        .map(|v| {
            assert!(v.is_finite(), "{label}: non-finite value {v}");
            v.to_bits()
        })
        .collect()
}

/// Bind packed carrier constants of `g` whose `PackedSourceName::linear_id()` equals `prefix` to `payload`.
fn bind_carriers(
    g: &Graph,
    prefix: &str,
    payload: &Arc<PackedPayload>,
    bound: &mut HashMap<ValueId, Value>,
) {
    for &id in g.inputs() {
        let Some(name) = g.meta(id).name() else {
            continue;
        };
        let Some(parsed) = poot_graph_ir::PackedSourceName::parse(&name) else {
            continue;
        };
        if parsed.linear_id() == prefix {
            bound.insert(
                id,
                Value::Packed(PackedComponentRef::new(Arc::clone(payload), parsed.role())),
            );
        }
    }
}

/// Dense projection `[N, K]` in checkpoint row-major order, traced as model tracers do (`Transpose(w) -> MatMul (+ Add)`).
fn trace_dense_proj(
    b: &Builder,
    x: Traced,
    name: &str,
    [n, k]: [usize; 2],
    (weight_dt, with_bias): (DType, bool),
    seed: u64,
    bound: &mut HashMap<ValueId, Value>,
) -> Traced {
    let w = b
        .constant(name, TensorType::new(vec![n, k], weight_dt))
        .unwrap();
    bound.insert(
        w.id(),
        Value::Host(dense_weight_tensor([n, k], weight_dt, seed)),
    );
    let wt = b.transpose(w, vec![1, 0]).unwrap();
    let bias = with_bias.then(|| {
        let bv = b
            .constant(&format!("{name}.bias"), TensorType::new(vec![n], weight_dt))
            .unwrap();
        let bt = match weight_dt {
            DType::F32 => HostTensor::f32(vec![n], f32_values(n, seed + 50, 0.2)),
            DType::BF16 => HostTensor::bf16(vec![n], bf16_words(n, seed + 50, 0.2)),
            _ => unreachable!(),
        };
        bound.insert(bv.id(), Value::Host(bt));
        if weight_dt == DType::F32 {
            bv
        } else {
            b.cast(bv, DType::F32).unwrap()
        }
    });
    ops::linear(b, x, wt, bias).unwrap()
}

/// SC-002 & SC-003: 3-way `q/k/v` (`SiblingOutput::Separate`, distinct `N_i`, with and without BF16 biases) and
/// 2-way SwiGLU & GeGLU (`SiblingOutput::Combined`) fuse into one `SiblingContraction` dispatch across all GPU
/// reference backends (`SpirvVulkan`, `Nvptx`, `AmdGcn(gfx1151)`), match the traced graph's CPU oracle `to_bits`,
/// emit zero weight casts, and leave resident weight tensors completely unconcatenated (ADR-0103).
#[test]
fn qkv_and_glu_fuse_with_oracle_parity_and_conserve_weight_residency_bytes() {
    let k = 256usize;
    let ns = [128usize, 64, 64];

    // 1. Dense 3-way Q/K/V (`BF16` and `F32`, unbiased and biased).
    for weight_dt in [DType::BF16, DType::F32] {
        for with_bias in [false, true] {
            let b = Builder::for_tests();
            let mut bound = HashMap::new();
            let x = b
                .slot_named(Slot::Activation, "x", TensorType::f32(vec![1, k]))
                .unwrap();
            bound.insert(
                x.id(),
                Value::Host(HostTensor::f32(vec![1, k], f32_values(k, 1, 1.0))),
            );
            let q = trace_dense_proj(
                &b,
                x,
                "q",
                [ns[0], k],
                (weight_dt, with_bias),
                10,
                &mut bound,
            );
            let kk = trace_dense_proj(
                &b,
                x,
                "k",
                [ns[1], k],
                (weight_dt, with_bias),
                20,
                &mut bound,
            );
            let v = trace_dense_proj(
                &b,
                x,
                "v",
                [ns[2], k],
                (weight_dt, with_bias),
                30,
                &mut bound,
            );
            let out = b.concat(1, &[q, kk, v]).unwrap();
            let g = b.finish(out).unwrap();
            let baseline_residency = const_residency_signature(&g);
            let want_bits = eval_bits("traced dense qkv", &g, &bound);

            for backend in reference_backends() {
                let program = compile_gpu(&g, backend);
                let cg = program.graph();
                // ADR-0103: zero weight concatenation; every constant retains its exact shape & dtype.
                assert_eq!(
                    const_residency_signature(cg),
                    baseline_residency,
                    "dense qkv {weight_dt:?} bias={with_bias} {backend:?}: weight residency changed"
                );
                let sibs: Vec<_> = cg
                    .eqns()
                    .iter()
                    .filter(|e| {
                        matches!(
                            &e.op,
                            OpKind::SiblingContraction {
                                kind: SiblingKind::Dense { .. },
                                output: SiblingOutput::Separate { epilogues },
                                ..
                            } if epilogues.len() == 3 && epilogues.iter().all(|ep| ep.is_some() == with_bias)
                        )
                    })
                    .collect();
                assert_eq!(
                    sibs.len(),
                    1,
                    "dense qkv {weight_dt:?} bias={with_bias} {backend:?}: expected 1 Separate SiblingContraction"
                );
                let side_plans = program
                    .planned()
                    .filter(|(_, p)| matches!(p, Plan::SideOutput { .. }))
                    .count();
                assert_eq!(side_plans, 2);
                let weight_casts = cg
                    .eqns()
                    .iter()
                    .filter(|e| matches!(e.op, OpKind::Cast { .. }))
                    .count();
                assert_eq!(weight_casts, 0, "no weight or bias cast should survive");
                let got_bits = eval_bits("compiled dense qkv", cg, &bound);
                assert_eq!(got_bits, want_bits);
            }
        }
    }

    // 2. Packed 3-way Q/K/V (`Q4_K` and `Q8_0`, with BF16 biases).
    for format in [WeightFormat::Q4_K, WeightFormat::Q8_0] {
        let b = Builder::for_tests();
        let mut bound = HashMap::new();
        let x = b
            .slot_named(Slot::Activation, "x", TensorType::f32(vec![1, k]))
            .unwrap();
        bound.insert(
            x.id(),
            Value::Host(HostTensor::f32(vec![1, k], f32_values(k, 2, 1.0))),
        );
        let pq = packed_payload(format, [ns[0], k], 101);
        let pk = packed_payload(format, [ns[1], k], 102);
        let pv = packed_payload(format, [ns[2], k], 103);
        let make_bias = |name: &str, n: usize, seed: u64, bound: &mut HashMap<ValueId, Value>| {
            let bv = b
                .constant(name, TensorType::new(vec![n], DType::BF16))
                .unwrap();
            bound.insert(
                bv.id(),
                Value::Host(HostTensor::bf16(vec![n], bf16_words(n, seed, 0.2))),
            );
            b.cast(bv, DType::F32).unwrap()
        };
        let bq = make_bias("bq", ns[0], 111, &mut bound);
        let bk = make_bias("bk", ns[1], 112, &mut bound);
        let bv = make_bias("bv", ns[2], 113, &mut bound);
        let q = packed_linear(&b, x, "pq", pq.weight(), None, Some(bq)).unwrap();
        let kk = packed_linear(&b, x, "pk", pk.weight(), None, Some(bk)).unwrap();
        let v = packed_linear(&b, x, "pv", pv.weight(), None, Some(bv)).unwrap();
        let out = b.concat(1, &[q, kk, v]).unwrap();
        let g = b.finish(out).unwrap();
        bind_carriers(&g, "pq", &pq, &mut bound);
        bind_carriers(&g, "pk", &pk, &mut bound);
        bind_carriers(&g, "pv", &pv, &mut bound);
        let baseline_residency = const_residency_signature(&g);
        let want_bits = eval_bits("traced packed qkv", &g, &bound);

        for backend in reference_backends() {
            let program = compile_gpu(&g, backend);
            let cg = program.graph();
            assert_eq!(const_residency_signature(cg), baseline_residency);
            let sib_count = cg
                .eqns()
                .iter()
                .filter(|e| {
                    matches!(
                        &e.op,
                        OpKind::SiblingContraction {
                            kind: SiblingKind::Packed { descriptors },
                            output: SiblingOutput::Separate { epilogues },
                            ..
                        } if descriptors.len() == 3 && epilogues.len() == 3
                    )
                })
                .count();
            assert_eq!(sib_count, 1, "packed qkv {format:?} {backend:?}");
            assert_eq!(eval_bits("compiled packed qkv", cg, &bound), want_bits);
        }
    }

    // 3. Combined 2-way SwiGLU and GeGLU (dense BF16 and packed Q4_K).
    let n_glu = 192usize;
    for is_geglu in [false, true] {
        // Dense BF16
        let b = Builder::for_tests();
        let mut bound = HashMap::new();
        let x = b
            .slot_named(Slot::Activation, "x", TensorType::f32(vec![1, k]))
            .unwrap();
        bound.insert(
            x.id(),
            Value::Host(HostTensor::f32(vec![1, k], f32_values(k, 3, 1.0))),
        );
        let gate = trace_dense_proj(
            &b,
            x,
            "gate",
            [n_glu, k],
            (DType::BF16, true),
            40,
            &mut bound,
        );
        let up = trace_dense_proj(&b, x, "up", [n_glu, k], (DType::BF16, true), 50, &mut bound);
        let out = if is_geglu {
            ops::geglu(&b, gate, up).unwrap()
        } else {
            ops::swiglu(&b, gate, up).unwrap()
        };
        let g = b.finish(out).unwrap();
        let baseline_residency = const_residency_signature(&g);
        let want_bits = eval_bits("traced dense glu", &g, &bound);

        for backend in reference_backends() {
            let program = compile_gpu(&g, backend);
            let cg = program.graph();
            assert_eq!(const_residency_signature(cg), baseline_residency);
            assert_eq!(
                launch_count(&program),
                1,
                "entire biased GLU MLP head is 1 launch"
            );
            assert!(matches!(
                &cg.eqns()[0].op,
                OpKind::SiblingContraction {
                    kind: SiblingKind::Dense {
                        weight: DType::BF16
                    },
                    output: SiblingOutput::Combined { siblings: 2, .. },
                    ..
                }
            ));
            assert_eq!(eval_bits("compiled dense glu", cg, &bound), want_bits);
        }

        // Packed Q4_K
        let bp = Builder::for_tests();
        let mut pbound = HashMap::new();
        let xp = bp
            .slot_named(Slot::Activation, "x", TensorType::f32(vec![1, k]))
            .unwrap();
        pbound.insert(
            xp.id(),
            Value::Host(HostTensor::f32(vec![1, k], f32_values(k, 4, 1.0))),
        );
        let pg = packed_payload(WeightFormat::Q4_K, [n_glu, k], 201);
        let pu = packed_payload(WeightFormat::Q4_K, [n_glu, k], 202);
        let gate_p = packed_linear(&bp, xp, "pg", pg.weight(), None, None).unwrap();
        let up_p = packed_linear(&bp, xp, "pu", pu.weight(), None, None).unwrap();
        let out_p = if is_geglu {
            ops::geglu(&bp, gate_p, up_p).unwrap()
        } else {
            ops::swiglu(&bp, gate_p, up_p).unwrap()
        };
        let gp = bp.finish(out_p).unwrap();
        bind_carriers(&gp, "pg", &pg, &mut pbound);
        bind_carriers(&gp, "pu", &pu, &mut pbound);
        let want_pbits = eval_bits("traced packed glu", &gp, &pbound);

        for backend in reference_backends() {
            let program = compile_gpu(&gp, backend);
            let cg = program.graph();
            assert_eq!(
                launch_count(&program),
                1,
                "packed GLU is 1 launch on {backend:?}"
            );
            assert!(matches!(
                &cg.eqns()[0].op,
                OpKind::SiblingContraction {
                    kind: SiblingKind::Packed { .. },
                    output: SiblingOutput::Combined { siblings: 2, .. },
                    ..
                }
            ));
            assert_eq!(eval_bits("compiled packed glu", cg, &pbound), want_pbits);
        }
    }
}

/// SC-002 (Metamorphic): permuting the trace order of independent sibling equations - all 6 permutations of
/// `(q, k, v)` with an intervening independent op, and both `(gate, up)` and `(up, gate)` trace orders for GLU -
/// fuses into the exact same single `SiblingContraction` launch count and bit-identical output (`to_bits`).
#[test]
fn metamorphic_sibling_permutations_fuse_to_identical_dispatches_and_bits() {
    let k = 128usize;
    let ns = [96usize, 64, 32];
    let act_tensor = HostTensor::f32(vec![1, k], f32_values(k, 700, 1.0));
    let w_tensors = [
        dense_weight_tensor([ns[0], k], DType::BF16, 701),
        dense_weight_tensor([ns[1], k], DType::BF16, 702),
        dense_weight_tensor([ns[2], k], DType::BF16, 703),
    ];

    let perms = [
        [0usize, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    let mut reference_bits: Option<Vec<u32>> = None;
    let mut reference_launches: Option<usize> = None;

    for perm in perms {
        let b = Builder::for_tests();
        let mut bound = HashMap::new();
        let x = b
            .slot_named(Slot::Activation, "x", TensorType::f32(vec![1, k]))
            .unwrap();
        bound.insert(x.id(), Value::Host(act_tensor.clone()));
        let mut traced_by_role: [Option<Traced>; 3] = [None, None, None];
        let mut side_note: Option<Traced> = None;
        for (step_idx, role) in perm.into_iter().enumerate() {
            let w = b
                .constant(
                    &format!("w.{role}"),
                    TensorType::new(vec![ns[role], k], DType::BF16),
                )
                .unwrap();
            bound.insert(w.id(), Value::Host(w_tensors[role].clone()));
            let wt = b.transpose(w, vec![1, 0]).unwrap();
            let p = ops::linear(&b, x, wt, None).unwrap();
            traced_by_role[role] = Some(p);
            if step_idx == 0 {
                // Interleave an independent equation between sibling projections so they are non-adjacent in trace order.
                side_note = Some(
                    b.slice(b.unary(ElementwiseUnOp::Neg, x).unwrap(), 1, 0, ns[2])
                        .unwrap(),
                );
            }
        }
        // Apply the interleaved note to fixed role 2 so every permutation computes the identical mathematical function.
        let r2 = b
            .binary(
                ElementwiseBinOp::Add,
                traced_by_role[2].unwrap(),
                side_note.unwrap(),
            )
            .unwrap();
        traced_by_role[2] = Some(r2);
        // Always assemble the final output in canonical `(0, 1, 2)` role order so outputs are comparable bit for bit.
        let joined = b
            .concat(
                1,
                &[
                    traced_by_role[0].unwrap(),
                    traced_by_role[1].unwrap(),
                    traced_by_role[2].unwrap(),
                ],
            )
            .unwrap();
        let g = b.finish(joined).unwrap();
        let program = compile_gpu(&g, Backend::AmdGcn(AmdArch::gfx1151()));
        let sib_count = program
            .graph()
            .eqns()
            .iter()
            .filter(|e| matches!(e.op, OpKind::SiblingContraction { .. }))
            .count();
        assert_eq!(
            sib_count, 1,
            "perm {perm:?} must fuse into 1 SiblingContraction"
        );
        let launches = launch_count(&program);
        let bits = eval_bits(&format!("perm {perm:?}"), program.graph(), &bound);
        if let Some(ref want) = reference_bits {
            assert_eq!(&bits, want, "perm {perm:?} bits diverged");
            assert_eq!(
                Some(launches),
                reference_launches,
                "perm {perm:?} launches diverged"
            );
        } else {
            reference_bits = Some(bits);
            reference_launches = Some(launches);
        }
    }

    // GLU order invariance: tracing `gate` before `up` vs `up` before `gate`.
    let w_gate = dense_weight_tensor([96, k], DType::BF16, 710);
    let w_up = dense_weight_tensor([96, k], DType::BF16, 711);
    let build_glu = |up_first: bool| -> (Program, Vec<u32>) {
        let b = Builder::for_tests();
        let mut bound = HashMap::new();
        let x = b
            .slot_named(Slot::Activation, "x", TensorType::f32(vec![1, k]))
            .unwrap();
        bound.insert(x.id(), Value::Host(act_tensor.clone()));
        let (gate, up) = if up_first {
            let wu = b
                .constant("wu", TensorType::new(vec![96, k], DType::BF16))
                .unwrap();
            let wg = b
                .constant("wg", TensorType::new(vec![96, k], DType::BF16))
                .unwrap();
            bound.insert(wu.id(), Value::Host(w_up.clone()));
            bound.insert(wg.id(), Value::Host(w_gate.clone()));
            let u = ops::linear(&b, x, b.transpose(wu, vec![1, 0]).unwrap(), None).unwrap();
            let g = ops::linear(&b, x, b.transpose(wg, vec![1, 0]).unwrap(), None).unwrap();
            (g, u)
        } else {
            let wg = b
                .constant("wg", TensorType::new(vec![96, k], DType::BF16))
                .unwrap();
            let wu = b
                .constant("wu", TensorType::new(vec![96, k], DType::BF16))
                .unwrap();
            bound.insert(wg.id(), Value::Host(w_gate.clone()));
            bound.insert(wu.id(), Value::Host(w_up.clone()));
            let g = ops::linear(&b, x, b.transpose(wg, vec![1, 0]).unwrap(), None).unwrap();
            let u = ops::linear(&b, x, b.transpose(wu, vec![1, 0]).unwrap(), None).unwrap();
            (g, u)
        };
        let out = ops::swiglu(&b, gate, up).unwrap();
        let g = b.finish(out).unwrap();
        let prog = compile_gpu(&g, Backend::Nvptx);
        let bits = eval_bits("glu order", prog.graph(), &bound);
        (prog, bits)
    };
    let (prog_gu, bits_gu) = build_glu(false);
    let (prog_ug, bits_ug) = build_glu(true);
    assert_eq!(launch_count(&prog_gu), 1);
    assert_eq!(launch_count(&prog_ug), 1);
    assert_eq!(bits_gu, bits_ug);
}

/// SC-002 (Near-miss refusals): intervening DAG dependency (`A -> mid -> B`), different activations, different `K`,
/// incompatible formats (`Q4_K` vs `Q6_K`, `BF16` vs `F32`), prefill `M > 1`, and an escaping/multi-use intermediate
/// in `Combined` mode all refuse cleanly without cycles, invalid graph edits, or numerical drift.
///
/// Mutation: in `ContractedDag::reaches` (`passes/sibling.rs`), return `false`; Case 1 (`A -> rmsnorm -> B` epilogue
/// leaf) contracts across the intervening norm into a 2-cycle and `compile` fails with
/// `the edit leaves an invalid graph: eqn 0: operand v11 used before def`.
#[test]
fn near_misses_refuse_cleanly_without_cycles_or_drift() {
    let backend = Backend::AmdGcn(AmdArch::gfx1151());
    let k = 256usize;
    let n = 64usize;

    // Case 1: Intervening dependency `A -> rmsnorm -> B` (B reads the same `x`, same `K`, same `BF16` format,
    // different `N` so Combined is ineligible, and B's epilogue adds `rmsnorm(A)` which cannot be folded into A).
    {
        let b = Builder::for_tests();
        let mut bound = HashMap::new();
        let x = b
            .slot_named(Slot::Activation, "x", TensorType::f32(vec![1, k]))
            .unwrap();
        bound.insert(
            x.id(),
            Value::Host(HostTensor::f32(vec![1, k], f32_values(k, 801, 1.0))),
        );
        let norm_w = b.constant("nw", TensorType::f32(vec![n])).unwrap();
        bound.insert(
            norm_w.id(),
            Value::Host(HostTensor::f32(vec![n], f32_values(n, 802, 1.0))),
        );
        let a = trace_dense_proj(&b, x, "a", [n, k], (DType::BF16, false), 803, &mut bound);
        let mid = ops::rmsnorm(&b, a, norm_w, 1e-5).unwrap();
        let b_raw = trace_dense_proj(&b, x, "b", [n, k], (DType::BF16, false), 804, &mut bound);
        // `b_out` folds `+ mid` into `b_raw`'s contraction epilogue, while `a` also escapes into `concat` so
        // `a` has 2 uses (`Combined` is ineligible, and `Separate` must see `a -> mid -> b_out`!).
        let b_out = b.binary(ElementwiseBinOp::Add, b_raw, mid).unwrap();
        let out = b.concat(1, &[a, b_out]).unwrap();
        let g = b.finish(out).unwrap();
        let want = eval_bits("intervening traced", &g, &bound);
        let prog = compile_gpu(&g, backend);
        assert!(
            prog.graph()
                .eqns()
                .iter()
                .all(|e| !matches!(e.op, OpKind::SiblingContraction { .. })),
            "intervening dependency A -> rmsnorm -> B must refuse sibling fusion"
        );
        assert_eq!(
            eval_bits("intervening compiled", prog.graph(), &bound),
            want
        );
    }

    // Case 2: Different activations (`x1` vs `x2` of identical `[1, K]` shape).
    {
        let b = Builder::for_tests();
        let mut bound = HashMap::new();
        let x1 = b
            .slot_named(Slot::Activation, "x1", TensorType::f32(vec![1, k]))
            .unwrap();
        let x2 = b.constant("x2", TensorType::f32(vec![1, k])).unwrap();
        bound.insert(
            x1.id(),
            Value::Host(HostTensor::f32(vec![1, k], f32_values(k, 811, 1.0))),
        );
        bound.insert(
            x2.id(),
            Value::Host(HostTensor::f32(vec![1, k], f32_values(k, 812, 1.0))),
        );
        let p1 = trace_dense_proj(&b, x1, "w1", [n, k], (DType::BF16, false), 813, &mut bound);
        let p2 = trace_dense_proj(&b, x2, "w2", [n, k], (DType::BF16, false), 814, &mut bound);
        let out = b.binary(ElementwiseBinOp::Add, p1, p2).unwrap();
        let g = b.finish(out).unwrap();
        let prog = compile_gpu(&g, backend);
        assert!(
            prog.graph()
                .eqns()
                .iter()
                .all(|e| !matches!(e.op, OpKind::SiblingContraction { .. })),
            "distinct activation ValueIds must not fuse"
        );
    }

    // Case 3: Different `K` (sliced prefix `[1, 128]` vs full `[1, 256]`).
    {
        let b = Builder::for_tests();
        let mut bound = HashMap::new();
        let x = b
            .slot_named(Slot::Activation, "x", TensorType::f32(vec![1, 256]))
            .unwrap();
        bound.insert(
            x.id(),
            Value::Host(HostTensor::f32(vec![1, 256], f32_values(256, 821, 1.0))),
        );
        let x_half = b.slice(x, 1, 0, 128).unwrap();
        let p1 = trace_dense_proj(&b, x, "w1", [n, 256], (DType::BF16, false), 822, &mut bound);
        let p2 = trace_dense_proj(
            &b,
            x_half,
            "w2",
            [n, 128],
            (DType::BF16, false),
            823,
            &mut bound,
        );
        let out = b.binary(ElementwiseBinOp::Add, p1, p2).unwrap();
        let g = b.finish(out).unwrap();
        let prog = compile_gpu(&g, backend);
        assert!(
            prog.graph()
                .eqns()
                .iter()
                .all(|e| !matches!(e.op, OpKind::SiblingContraction { .. })),
            "different K contractions must not fuse"
        );
    }

    // Case 4: Incompatible weight formats (`Q4_K` vs `Q6_K`, and `BF16` vs `F32` reading the exact same `x`).
    {
        let b = Builder::for_tests();
        let mut bound = HashMap::new();
        let x = b
            .slot_named(Slot::Activation, "x", TensorType::f32(vec![1, k]))
            .unwrap();
        bound.insert(
            x.id(),
            Value::Host(HostTensor::f32(vec![1, k], f32_values(k, 831, 1.0))),
        );
        let p_q4 = packed_payload(WeightFormat::Q4_K, [n, k], 832);
        let p_q6 = packed_payload(WeightFormat::Q6_K, [n, k], 833);
        let y4 = packed_linear(&b, x, "q4", p_q4.weight(), None, None).unwrap();
        let y6 = packed_linear(&b, x, "q6", p_q6.weight(), None, None).unwrap();
        let yd_bf16 = trace_dense_proj(&b, x, "dbf", [n, k], (DType::BF16, false), 834, &mut bound);
        let yd_f32 = trace_dense_proj(&b, x, "df32", [n, k], (DType::F32, false), 835, &mut bound);
        let sum1 = b.binary(ElementwiseBinOp::Add, y4, y6).unwrap();
        let sum2 = b.binary(ElementwiseBinOp::Add, yd_bf16, yd_f32).unwrap();
        let out = b.binary(ElementwiseBinOp::Add, sum1, sum2).unwrap();
        let g = b.finish(out).unwrap();
        bind_carriers(&g, "q4", &p_q4, &mut bound);
        bind_carriers(&g, "q6", &p_q6, &mut bound);
        let want = eval_bits("mixed formats traced", &g, &bound);
        let prog = compile_gpu(&g, backend);
        assert!(
            prog.graph()
                .eqns()
                .iter()
                .all(|e| !matches!(e.op, OpKind::SiblingContraction { .. })),
            "Q4_K vs Q6_K and BF16 vs F32 must not fuse together"
        );
        assert_eq!(
            eval_bits("mixed formats compiled", prog.graph(), &bound),
            want
        );
    }

    // Case 5: Prefill `M > 1` (`[2, K]`): `Separate` fuses into `SiblingTiled` (POOT-1776), while `Combined`
    // (SwiGLU at `M > 1`) remains out of scope and refuses `SiblingOutput::Combined`.
    {
        let b = Builder::for_tests();
        let mut bound = HashMap::new();
        let x = b
            .slot_named(Slot::Activation, "x", TensorType::f32(vec![2, k]))
            .unwrap();
        bound.insert(
            x.id(),
            Value::Host(HostTensor::f32(vec![2, k], f32_values(2 * k, 841, 1.0))),
        );
        let p1 = trace_dense_proj(&b, x, "w1", [n, k], (DType::BF16, false), 842, &mut bound);
        let p2 = trace_dense_proj(&b, x, "w2", [n, k], (DType::BF16, false), 843, &mut bound);
        let out = b.concat(1, &[p1, p2]).unwrap();
        let g = b.finish(out).unwrap();
        let want = eval_bits("m>1 separate traced", &g, &bound);
        let prog = compile_gpu(&g, backend);
        let sib = prog
            .planned()
            .find(|(e, _)| matches!(e.op, OpKind::SiblingContraction { .. }))
            .expect("M > 1 Separate siblings fuse into SiblingContraction");
        assert!(
            matches!(
                prog.kernel_choice(sib.0),
                poot_graph_plan::KernelChoice::Generated(
                    poot_kernelgen::KernelRequest::Contraction(
                        poot_kernelgen::ContractionSpec::SiblingTiled(_)
                    )
                )
            ),
            "M > 1 SiblingContraction must lower to ContractionSpec::SiblingTiled"
        );
        assert_eq!(
            eval_bits("m>1 separate compiled", prog.graph(), &bound),
            want
        );

        // M > 1 Combined (SwiGLU) must refuse `SiblingOutput::Combined`.
        let b2 = Builder::for_tests();
        let mut bound2 = HashMap::new();
        let x2 = b2
            .slot_named(Slot::Activation, "x", TensorType::f32(vec![2, k]))
            .unwrap();
        bound2.insert(
            x2.id(),
            Value::Host(HostTensor::f32(vec![2, k], f32_values(2 * k, 844, 1.0))),
        );
        let gate = trace_dense_proj(
            &b2,
            x2,
            "wg",
            [n, k],
            (DType::BF16, false),
            845,
            &mut bound2,
        );
        let up = trace_dense_proj(
            &b2,
            x2,
            "wu",
            [n, k],
            (DType::BF16, false),
            846,
            &mut bound2,
        );
        let glu = ops::swiglu(&b2, gate, up).unwrap();
        let g2 = b2.finish(glu).unwrap();
        let want2 = eval_bits("m>1 combined traced", &g2, &bound2);
        let prog2 = compile_gpu(&g2, backend);
        assert!(
            prog2.graph().eqns().iter().all(|e| !matches!(
                e.op,
                OpKind::SiblingContraction {
                    output: SiblingOutput::Combined { .. },
                    ..
                }
            )),
            "M > 1 GLU must not emit SiblingOutput::Combined"
        );
        assert_eq!(
            eval_bits("m>1 combined compiled", prog2.graph(), &bound2),
            want2
        );
    }

    // Case 6: Multi-use / escaping intermediate in Combined GLU (`silu(gate)` is also read outside `mul(silu(gate), up)`).
    // Note: when `gate_raw` itself only feeds `silu(gate_raw)` and `up_raw` only feeds `mul`, `(gate_raw, up_raw)` CAN
    // fuse in `Separate` mode ONLY if `silu(gate_raw)` is not folded into `gate_raw` first! Here `fuse_contraction_epilogues`
    // folds `silu` into the gate epilogue (2 uses: `mul` with `up` AND `concat` escape), and the up epilogue folds `mul(..., gate)`,
    // so gate -> up is a direct edge and BOTH `Combined` and `Separate` must refuse!
    {
        let b = Builder::for_tests();
        let mut bound = HashMap::new();
        let x = b
            .slot_named(Slot::Activation, "x", TensorType::f32(vec![1, k]))
            .unwrap();
        bound.insert(
            x.id(),
            Value::Host(HostTensor::f32(vec![1, k], f32_values(k, 851, 1.0))),
        );
        let gate = trace_dense_proj(&b, x, "gate", [n, k], (DType::BF16, false), 852, &mut bound);
        let gate_act = ops::silu(&b, gate).unwrap();
        let up = trace_dense_proj(&b, x, "up", [n, k], (DType::BF16, false), 853, &mut bound);
        let prod = b.binary(ElementwiseBinOp::Mul, gate_act, up).unwrap();
        // `gate_act` escapes alongside `prod`!
        let out = b.concat(1, &[gate_act, prod]).unwrap();
        let g = b.finish(out).unwrap();
        let want = eval_bits("escaping gate traced", &g, &bound);
        let prog = compile_gpu(&g, backend);
        assert!(
            prog.graph().eqns().iter().all(|e| !matches!(
                e.op,
                OpKind::SiblingContraction {
                    output: SiblingOutput::Combined { .. },
                    ..
                }
            )),
            "escaping gate_act must refuse Combined fusion"
        );
        assert_eq!(
            eval_bits("escaping gate compiled", prog.graph(), &bound),
            want
        );
    }

    // Case 7a: 1-layer Prologue (`None`) + `LayerIndex(0)` + Epilogue (`None`) cross-stage near-miss (`Separate`).
    {
        let b = Builder::for_tests();
        let mut bound = HashMap::new();
        let x = b
            .slot_named(Slot::Activation, "x", TensorType::f32(vec![1, k]))
            .unwrap();
        bound.insert(
            x.id(),
            Value::Host(HostTensor::f32(vec![1, k], f32_values(k, 861, 1.0))),
        );
        // Prologue (`layer: None`) contraction reading `x`.
        let p0 = trace_dense_proj(&b, x, "pro0", [n, k], (DType::BF16, false), 862, &mut bound);
        // Single tagged decoder layer (`LayerIndex(0)`): one consumer of `p0` and one independent op `l_indep`.
        let (l_use, l_indep) = {
            let _layer = b.layer_scope(0);
            let l_use = b.unary(ElementwiseUnOp::Neg, p0).unwrap();
            let l_indep = b
                .slice(b.unary(ElementwiseUnOp::Exp, x).unwrap(), 1, 0, n)
                .unwrap();
            (l_use, l_indep)
        };
        // Epilogue (`layer: None`) contraction reading the same `x` and `K` while consuming `l_indep` in its
        // epilogue (creating `p0 -> l_use`, `l_indep -> e0`: valid antichain if run_id were conflated).
        let e0_raw = trace_dense_proj(&b, x, "ep0", [n, k], (DType::BF16, false), 864, &mut bound);
        let e0 = b.binary(ElementwiseBinOp::Add, e0_raw, l_indep).unwrap();
        let out = b.concat(1, &[l_use, e0]).unwrap();
        let g = b.finish(out).unwrap();
        assert!(g.layer_runs().is_ok());
        let want = eval_bits("prologue epilogue layer0 separate traced", &g, &bound);
        let prog = compile_gpu(&g, backend);
        assert!(
            prog.graph().layer_runs().is_ok(),
            "Prologue/Layer0/Epilogue Separate must preserve contiguous layer_runs: {:?}",
            prog.graph().layer_runs()
        );
        assert!(
            prog.graph()
                .eqns()
                .iter()
                .all(|e| !matches!(e.op, OpKind::SiblingContraction { .. })),
            "Prologue and Epilogue contractions across LayerIndex(0) must not fuse (Separate)"
        );
        assert_eq!(
            eval_bits(
                "prologue epilogue layer0 separate compiled",
                prog.graph(),
                &bound
            ),
            want
        );
    }

    // Case 7b: 1-layer Prologue (`None`) + `LayerIndex(0)` + Epilogue (`None`) cross-stage near-miss (`Combined`).
    {
        let b = Builder::for_tests();
        let mut bound = HashMap::new();
        let x = b
            .slot_named(Slot::Activation, "x", TensorType::f32(vec![1, k]))
            .unwrap();
        bound.insert(
            x.id(),
            Value::Host(HostTensor::f32(vec![1, k], f32_values(k, 866, 1.0))),
        );
        let p_comb = trace_dense_proj(
            &b,
            x,
            "pro_comb",
            [n, k],
            (DType::BF16, false),
            867,
            &mut bound,
        );
        let p_silu = ops::silu(&b, p_comb).unwrap();
        let l_keep = {
            let _layer = b.layer_scope(0);
            b.unary(ElementwiseUnOp::Neg, x).unwrap()
        };
        let ep_comb_raw = trace_dense_proj(
            &b,
            x,
            "ep_comb",
            [n, k],
            (DType::BF16, false),
            868,
            &mut bound,
        );
        let ep_comb = b
            .binary(ElementwiseBinOp::Mul, p_silu, ep_comb_raw)
            .unwrap();
        let out = b
            .binary(
                ElementwiseBinOp::Add,
                ep_comb,
                b.slice(l_keep, 1, 0, n).unwrap(),
            )
            .unwrap();
        let g = b.finish(out).unwrap();
        assert!(g.layer_runs().is_ok());
        let want = eval_bits("prologue epilogue layer0 combined traced", &g, &bound);
        let prog = compile_gpu(&g, backend);
        assert!(
            prog.graph().layer_runs().is_ok(),
            "Prologue/Layer0/Epilogue Combined must preserve contiguous layer_runs: {:?}",
            prog.graph().layer_runs()
        );
        assert!(
            prog.graph()
                .eqns()
                .iter()
                .all(|e| !matches!(e.op, OpKind::SiblingContraction { .. })),
            "Prologue and Epilogue contractions across LayerIndex(0) must not fuse (Combined)"
        );
        assert_eq!(
            eval_bits(
                "prologue epilogue layer0 combined compiled",
                prog.graph(),
                &bound
            ),
            want
        );
    }

    // Case 8: Shared extra leaf deduplication in `Combined` mode (`silu(gate + shared_bias) * (up + shared_bias)`).
    {
        let b = Builder::for_tests();
        let mut bound = HashMap::new();
        let x = b
            .slot_named(Slot::Activation, "x", TensorType::f32(vec![1, k]))
            .unwrap();
        bound.insert(
            x.id(),
            Value::Host(HostTensor::f32(vec![1, k], f32_values(k, 871, 1.0))),
        );
        let bias = b
            .constant("shared_bias", TensorType::new(vec![n], DType::BF16))
            .unwrap();
        bound.insert(
            bias.id(),
            Value::Host(HostTensor::bf16(vec![n], bf16_words(n, 872, 0.25))),
        );
        let bias_f32 = b.cast(bias, DType::F32).unwrap();
        let gate_w = b
            .constant("wg_shared", TensorType::new(vec![n, k], DType::BF16))
            .unwrap();
        let up_w = b
            .constant("wu_shared", TensorType::new(vec![n, k], DType::BF16))
            .unwrap();
        bound.insert(
            gate_w.id(),
            Value::Host(dense_weight_tensor([n, k], DType::BF16, 873)),
        );
        bound.insert(
            up_w.id(),
            Value::Host(dense_weight_tensor([n, k], DType::BF16, 874)),
        );
        let gate_raw = ops::linear(&b, x, b.transpose(gate_w, vec![1, 0]).unwrap(), None).unwrap();
        let up_raw = ops::linear(&b, x, b.transpose(up_w, vec![1, 0]).unwrap(), None).unwrap();
        let gate_biased = b.binary(ElementwiseBinOp::Add, gate_raw, bias_f32).unwrap();
        let up_biased = b.binary(ElementwiseBinOp::Add, up_raw, bias_f32).unwrap();
        let out = ops::swiglu(&b, gate_biased, up_biased).unwrap();
        let g = b.finish(out).unwrap();
        let want = eval_bits("shared extra leaf glu traced", &g, &bound);
        let prog = compile_gpu(&g, backend);
        let cg = prog.graph();
        let sib = cg
            .eqns()
            .iter()
            .find(|e| {
                matches!(
                    e.op,
                    OpKind::SiblingContraction {
                        output: SiblingOutput::Combined { siblings: 2, .. },
                        ..
                    }
                )
            })
            .expect("expected Combined SiblingContraction");
        let unique_inputs: std::collections::HashSet<_> = sib.inputs.iter().collect();
        assert_eq!(
            unique_inputs.len(),
            sib.inputs.len(),
            "shared extra leaf must be deduplicated in Combined SiblingContraction: {:?}",
            sib.inputs
        );
        assert_eq!(
            cg.eqns()
                .iter()
                .filter(|e| matches!(e.op, OpKind::Cast { .. }))
                .count(),
            0,
            "deduplicated shared BF16 bias must fold without leaving Cast"
        );
        assert_eq!(
            eval_bits("shared extra leaf glu compiled", cg, &bound),
            want
        );
    }
}
