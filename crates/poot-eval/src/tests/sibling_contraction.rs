//! Decomposition and `SideOutput` parity tests for [`OpKind::SiblingContraction`]:
//! - 2-, 3-, and 4-way `SiblingOutput::Separate` over dense (`F32`, `BF16`) and packed (`Q4_K`, `Q8_0`) weights with
//!   distinct `N_i` and per-sibling epilogues match independently traced single-sibling primitive chains bit for bit.
//! - `SiblingOutput::Combined` SwiGLU, GeGLU, biased GLU, and 3-way closed pointwise regions over dense (`F32`,
//!   `BF16`) and packed (`Q4_K`, `Q8_0`) weights match independently traced chains bit for bit across all
//!   [`EvalOptions`] modes.

use std::collections::HashMap;
use std::sync::Arc;

use poot_graph_ir::{
    Atom, Builder, ContractionRows, ElementwiseBinOp, ElementwiseUnOp, FusedOp, FusedOperand,
    FusedRegion, FusedStep, Graph, LocalId, OpKind, OperandPrecision, Scalar, SiblingKind,
    SiblingOutput, Slot, Storage, TensorType, ValueId, ops, packed_source_constants,
};
use poot_quant::{
    PackedComponentRef, PackedPayload, PackedWeight, SourceRole, StoredBytes, WeightFormat,
};
use poot_tensor::{DType, HostTensor};

use super::composites::assert_bits_equal;
use crate::observer::EvalObserver;
use crate::{EvalOptions, Value, eval};

struct NoOpObserver;
impl EvalObserver for NoOpObserver {}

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

fn dense_weight(shape: [usize; 2], dtype: DType, seed: u64) -> HostTensor {
    let count = shape[0] * shape[1];
    match dtype {
        DType::F32 => HostTensor::f32(shape.to_vec(), f32_values(count, seed, 0.75)),
        DType::BF16 => HostTensor::bf16(shape.to_vec(), bf16_words(count, seed, 0.75)),
        other => panic!("unexpected dense test dtype {other:?}"),
    }
}

fn hex_bytes(text: &str) -> Vec<u8> {
    (0..text.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&text[i..i + 2], 16).unwrap())
        .collect()
}

/// Deterministic valid GGUF block bytes for `rows` rows of `k` logical weights in `Q4_K` (`k % 256 == 0`) or
/// `Q8_0` (`k % 32 == 0`), seeded from proven non-NaN base blocks and permuted per block.
fn packed_payload(format: WeightFormat, shape: [usize; 2], seed: u64) -> Arc<PackedPayload> {
    let base_block = match format {
        WeightFormat::Q8_0 => {
            hex_bytes("04230f9e167c0081016eefe8f408aad58096763bee663bf085c2c81e773207646c57")
        }
        WeightFormat::Q4_K => hex_bytes(concat!(
            "451fc9219d1b645efb1d0f891f7c9a3575baad5711b8b0937499e433c92297b3",
            "75d815440095827c5450bb1709de3034def600c254b5c9d329f373a8c85aba7e",
            "e354b9a43dae4cf652843c4f9a82d24f47705a7fd09054d8eb19d3fc8eee07ed",
            "1bce13c0b61a602e2962b5d55aa5f7a312de08a01e726c42af359e0fc5d702ae",
            "dbd3a000d371cb5ca84a616b0201a2ac",
        )),
        other => panic!("unexpected packed test format {other:?}"),
    };
    let block_elems = match format {
        WeightFormat::Q8_0 => 32,
        WeightFormat::Q4_K => 256,
        other => panic!("unexpected packed test format {other:?}"),
    };
    assert_eq!(shape[1] % block_elems, 0);
    let blocks = shape[0] * (shape[1] / block_elems);
    let header_bytes = match format {
        WeightFormat::Q8_0 => 2,
        WeightFormat::Q4_K => 4,
        _ => unreachable!(),
    };
    let mut bytes = Vec::with_capacity(blocks * base_block.len());
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    for _ in 0..blocks {
        // Keep the half-precision scale header finite while mutating quantized payload bytes.
        bytes.extend_from_slice(&base_block[..header_bytes]);
        for &b in &base_block[header_bytes..] {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            bytes.push(b ^ (state >> 48) as u8);
        }
    }
    let descriptor = PackedWeight::try_new(format, shape).unwrap();
    Arc::new(
        PackedPayload::try_new(descriptor, [(SourceRole::Blocks, StoredBytes::from(bytes))])
            .unwrap(),
    )
}

fn eval_all_modes(label: &str, g: &Graph, inputs: &HashMap<ValueId, Value>) -> HostTensor {
    let plain = eval(g, inputs, EvalOptions::default())
        .unwrap_or_else(|e| panic!("{label}: default eval failed: {e}"))
        .output
        .into_host()
        .unwrap();
    let mut obs = NoOpObserver;
    let observed = eval(g, inputs, EvalOptions::default().observer(&mut obs))
        .unwrap_or_else(|e| panic!("{label}: observer eval failed: {e}"))
        .output
        .into_host()
        .unwrap();
    let kept = eval(g, inputs, EvalOptions::default().keep_environment())
        .unwrap_or_else(|e| panic!("{label}: keep_environment eval failed: {e}"))
        .output
        .into_host()
        .unwrap();
    assert_bits_equal(&observed, &plain, &format!("{label} (observer)"));
    assert_bits_equal(&kept, &plain, &format!("{label} (keep_environment)"));
    plain
}

fn bias_add_region(bias_dtype: DType) -> FusedRegion {
    if bias_dtype == DType::F32 {
        FusedRegion {
            n_inputs: 2,
            steps: vec![FusedStep {
                op: FusedOp::Binary(ElementwiseBinOp::Add),
                inputs: vec![
                    FusedOperand::Local(LocalId::new(0)),
                    FusedOperand::Local(LocalId::new(1)),
                ],
            }],
            output: LocalId::new(2),
            pack: Vec::new(),
        }
    } else {
        FusedRegion {
            n_inputs: 2,
            steps: vec![
                FusedStep {
                    op: FusedOp::Cast { to: DType::F32 },
                    inputs: vec![FusedOperand::Local(LocalId::new(1))],
                },
                FusedStep {
                    op: FusedOp::Binary(ElementwiseBinOp::Add),
                    inputs: vec![
                        FusedOperand::Local(LocalId::new(0)),
                        FusedOperand::Local(LocalId::new(2)),
                    ],
                },
            ],
            output: LocalId::new(3),
            pack: Vec::new(),
        }
    }
}

fn eval_decomposition(label: &str, g: &Graph, inputs: &HashMap<ValueId, Value>) -> HostTensor {
    let eqn = &g.eqns()[0];
    let operand_tys: Vec<TensorType> = eqn
        .inputs
        .iter()
        .map(|atom| match atom {
            Atom::Value(id) => g.aval(*id).clone(),
            Atom::Lit(s) => TensorType::scalar(s.dtype()),
        })
        .collect();
    let decomp = poot_graph_ir::decompose::decompose(
        &eqn.op,
        &operand_tys,
        poot_graph_ir::TraceLimits::for_tests(),
    )
    .unwrap_or_else(|e| panic!("{label}: decompose failed: {e}"))
    .unwrap_or_else(|| panic!("{label}: composite decomposes"));
    let mut decomp_inputs = HashMap::new();
    for (atom, &param_id) in eqn.inputs.iter().zip(&decomp.operands) {
        let Atom::Value(src_id) = atom else {
            panic!("{label}: expected value operand");
        };
        decomp_inputs.insert(param_id, inputs[src_id].clone());
    }
    eval_all_modes(
        &format!("{label} decomposition"),
        &decomp.graph,
        &decomp_inputs,
    )
}

fn silu_steps(steps: &mut Vec<FusedStep>, input: LocalId, next_local: &mut usize) -> LocalId {
    let push = |steps: &mut Vec<FusedStep>, next: &mut usize, op, inputs| -> LocalId {
        let out = LocalId::new(*next);
        *next += 1;
        steps.push(FusedStep { op, inputs });
        out
    };
    let neg = push(
        steps,
        next_local,
        FusedOp::Unary(ElementwiseUnOp::Neg),
        vec![FusedOperand::Local(input)],
    );
    let exp = push(
        steps,
        next_local,
        FusedOp::Unary(ElementwiseUnOp::Exp),
        vec![FusedOperand::Local(neg)],
    );
    let denom = push(
        steps,
        next_local,
        FusedOp::Binary(ElementwiseBinOp::Add),
        vec![
            FusedOperand::Local(exp),
            FusedOperand::Lit(Scalar::F32(1.0)),
        ],
    );
    push(
        steps,
        next_local,
        FusedOp::Binary(ElementwiseBinOp::Div),
        vec![FusedOperand::Local(input), FusedOperand::Local(denom)],
    )
}

fn gelu_steps(steps: &mut Vec<FusedStep>, input: LocalId, next_local: &mut usize) -> LocalId {
    let push = |steps: &mut Vec<FusedStep>, next: &mut usize, op, inputs| -> LocalId {
        let out = LocalId::new(*next);
        *next += 1;
        steps.push(FusedStep { op, inputs });
        out
    };
    let cx = push(
        steps,
        next_local,
        FusedOp::Binary(ElementwiseBinOp::Mul),
        vec![
            FusedOperand::Local(input),
            FusedOperand::Lit(Scalar::F32(0.044715)),
        ],
    );
    let cx2 = push(
        steps,
        next_local,
        FusedOp::Binary(ElementwiseBinOp::Mul),
        vec![FusedOperand::Local(cx), FusedOperand::Local(input)],
    );
    let cubic = push(
        steps,
        next_local,
        FusedOp::Binary(ElementwiseBinOp::Mul),
        vec![FusedOperand::Local(cx2), FusedOperand::Local(input)],
    );
    let inner = push(
        steps,
        next_local,
        FusedOp::Binary(ElementwiseBinOp::Add),
        vec![FusedOperand::Local(input), FusedOperand::Local(cubic)],
    );
    let z = push(
        steps,
        next_local,
        FusedOp::Binary(ElementwiseBinOp::Mul),
        vec![
            FusedOperand::Local(inner),
            FusedOperand::Lit(Scalar::F32((2.0_f32 / std::f32::consts::PI).sqrt())),
        ],
    );
    let neg2z = push(
        steps,
        next_local,
        FusedOp::Binary(ElementwiseBinOp::Mul),
        vec![FusedOperand::Local(z), FusedOperand::Lit(Scalar::F32(-2.0))],
    );
    let e = push(
        steps,
        next_local,
        FusedOp::Unary(ElementwiseUnOp::Exp),
        vec![FusedOperand::Local(neg2z)],
    );
    let den = push(
        steps,
        next_local,
        FusedOp::Binary(ElementwiseBinOp::Add),
        vec![FusedOperand::Local(e), FusedOperand::Lit(Scalar::F32(1.0))],
    );
    push(
        steps,
        next_local,
        FusedOp::Binary(ElementwiseBinOp::Div),
        vec![FusedOperand::Local(input), FusedOperand::Local(den)],
    )
}

fn swiglu_region() -> FusedRegion {
    let mut steps = Vec::new();
    let mut next = 2usize;
    let gate = silu_steps(&mut steps, LocalId::new(0), &mut next);
    let out = LocalId::new(next);
    steps.push(FusedStep {
        op: FusedOp::Binary(ElementwiseBinOp::Mul),
        inputs: vec![
            FusedOperand::Local(gate),
            FusedOperand::Local(LocalId::new(1)),
        ],
    });
    FusedRegion {
        n_inputs: 2,
        steps,
        output: out,
        pack: Vec::new(),
    }
}

fn geglu_region() -> FusedRegion {
    let mut steps = Vec::new();
    let mut next = 2usize;
    let gate = gelu_steps(&mut steps, LocalId::new(0), &mut next);
    let out = LocalId::new(next);
    steps.push(FusedStep {
        op: FusedOp::Binary(ElementwiseBinOp::Mul),
        inputs: vec![
            FusedOperand::Local(gate),
            FusedOperand::Local(LocalId::new(1)),
        ],
    });
    FusedRegion {
        n_inputs: 2,
        steps,
        output: out,
        pack: Vec::new(),
    }
}

fn biased_swiglu_bf16_region() -> FusedRegion {
    // Inputs: [gate_sum, up_sum, b_gate(BF16), b_up(BF16)]
    let mut steps = Vec::new();
    let mut next = 4usize;
    let push = |steps: &mut Vec<FusedStep>, next: &mut usize, op, inputs| -> LocalId {
        let out = LocalId::new(*next);
        *next += 1;
        steps.push(FusedStep { op, inputs });
        out
    };
    let bg = push(
        &mut steps,
        &mut next,
        FusedOp::Cast { to: DType::F32 },
        vec![FusedOperand::Local(LocalId::new(2))],
    );
    let bu = push(
        &mut steps,
        &mut next,
        FusedOp::Cast { to: DType::F32 },
        vec![FusedOperand::Local(LocalId::new(3))],
    );
    let g_plus = push(
        &mut steps,
        &mut next,
        FusedOp::Binary(ElementwiseBinOp::Add),
        vec![
            FusedOperand::Local(LocalId::new(0)),
            FusedOperand::Local(bg),
        ],
    );
    let u_plus = push(
        &mut steps,
        &mut next,
        FusedOp::Binary(ElementwiseBinOp::Add),
        vec![
            FusedOperand::Local(LocalId::new(1)),
            FusedOperand::Local(bu),
        ],
    );
    let g_act = silu_steps(&mut steps, g_plus, &mut next);
    let out = push(
        &mut steps,
        &mut next,
        FusedOp::Binary(ElementwiseBinOp::Mul),
        vec![FusedOperand::Local(g_act), FusedOperand::Local(u_plus)],
    );
    FusedRegion {
        n_inputs: 4,
        steps,
        output: out,
        pack: Vec::new(),
    }
}

fn three_way_combined_region() -> FusedRegion {
    // add(mul(silu(s0), s1), s2)
    let mut steps = Vec::new();
    let mut next = 3usize;
    let gate = silu_steps(&mut steps, LocalId::new(0), &mut next);
    let prod = LocalId::new(next);
    next += 1;
    steps.push(FusedStep {
        op: FusedOp::Binary(ElementwiseBinOp::Mul),
        inputs: vec![
            FusedOperand::Local(gate),
            FusedOperand::Local(LocalId::new(1)),
        ],
    });
    let out = LocalId::new(next);
    steps.push(FusedStep {
        op: FusedOp::Binary(ElementwiseBinOp::Add),
        inputs: vec![
            FusedOperand::Local(prod),
            FusedOperand::Local(LocalId::new(2)),
        ],
    });
    FusedRegion {
        n_inputs: 3,
        steps,
        output: out,
        pack: Vec::new(),
    }
}

/// SC-001 (dense Separate): 2-, 3-, and 4-way dense `SiblingContraction` (`F32` and `BF16`) with ragged `N_i`
/// and mixed per-sibling epilogues (BF16 widened bias, plain contraction, F32 bias) match independently traced
/// single-sibling primitive chains bit for bit across all outputs (`eqn.out` and every `SideOutput`) and match
/// `Graph::decompose()`.
#[test]
fn separate_dense_2_3_4_way_sibling_contractions_match_primitive_chains_to_bits() {
    let k = 32usize;
    let ns_cases: &[&[usize]] = &[&[48, 16], &[64, 16, 16], &[48, 32, 16, 8]];
    for &weight_dt in &[DType::F32, DType::BF16] {
        for ns in ns_cases {
            let s_count = ns.len();
            let act_tensor = HostTensor::f32(vec![1, k], f32_values(k, 101, 1.0));
            let weights: Vec<HostTensor> = ns
                .iter()
                .enumerate()
                .map(|(i, &n)| dense_weight([n, k], weight_dt, 200 + i as u64))
                .collect();
            // Alternate epilogues across siblings: s=0 BF16 bias, s=1 None, s=2 F32 bias, s=3 BF16 bias.
            let biases: Vec<Option<HostTensor>> = ns
                .iter()
                .enumerate()
                .map(|(i, &n)| match i % 3 {
                    0 => Some(HostTensor::bf16(
                        vec![n],
                        bf16_words(n, 300 + i as u64, 0.25),
                    )),
                    1 => None,
                    _ => Some(HostTensor::f32(
                        vec![n],
                        f32_values(n, 300 + i as u64, 0.25),
                    )),
                })
                .collect();
            let epilogues: Vec<Option<FusedRegion>> = biases
                .iter()
                .map(|b| b.as_ref().map(|t| bias_add_region(t.dtype())))
                .collect();

            // Build the composite graph returning concat([out_0, side_1, ..], axis = 1) so one eval checks all S outputs.
            let b = Builder::for_tests();
            let x = b
                .slot_named(Slot::Activation, "x", TensorType::f32(vec![1, k]))
                .unwrap();
            let w_vars: Vec<_> = weights
                .iter()
                .enumerate()
                .map(|(i, w)| {
                    b.constant(
                        &format!("w.{i}"),
                        TensorType::new(w.shape().to_vec(), w.dtype()),
                    )
                    .unwrap()
                })
                .collect();
            let bias_vars: Vec<Option<_>> = biases
                .iter()
                .enumerate()
                .map(|(i, bias)| {
                    bias.as_ref().map(|t| {
                        b.constant(
                            &format!("b.{i}"),
                            TensorType::new(t.shape().to_vec(), t.dtype()),
                        )
                        .unwrap()
                    })
                })
                .collect();

            let mut plan = b.append_plan(0).unwrap();
            let mut operands = vec![Atom::Value(x.id())];
            operands.extend(w_vars.iter().map(|w| Atom::Value(w.id())));
            operands.extend(bias_vars.iter().flatten().map(|bv| Atom::Value(bv.id())));

            let primary = plan
                .equation(
                    OpKind::SiblingContraction {
                        kind: SiblingKind::Dense { weight: weight_dt },
                        prologue: None,
                        output: SiblingOutput::Separate { epilogues },
                        precision: OperandPrecision::Exact,
                    },
                    operands,
                )
                .unwrap();
            let mut all_outs = vec![primary.id()];
            for (side_idx, &n) in ns[1..].iter().enumerate() {
                let side = plan
                    .equation(
                        OpKind::SideOutput {
                            index: side_idx,
                            ty: TensorType::f32(vec![1, n]),
                        },
                        vec![Atom::Value(primary.id())],
                    )
                    .unwrap();
                all_outs.push(side.id());
            }
            let joined = plan
                .equation(
                    OpKind::Concat { axis: 1 },
                    all_outs.into_iter().map(Atom::Value).collect(),
                )
                .unwrap();
            plan.declare_result(joined).unwrap();
            let mut prep = b.preflight_append(plan).unwrap();
            let out = b.commit_append(&mut prep).unwrap();
            let composite_graph = b.finish(out).unwrap();

            let mut bound: HashMap<ValueId, Value> =
                HashMap::from([(x.id(), Value::Host(act_tensor.clone()))]);
            for (v, t) in w_vars.iter().zip(&weights) {
                bound.insert(v.id(), Value::Host(t.clone()));
            }
            for (v, t) in bias_vars.iter().zip(&biases) {
                if let (Some(v), Some(t)) = (v, t) {
                    bound.insert(v.id(), Value::Host(t.clone()));
                }
            }

            let label = format!("dense Separate {s_count}-way {weight_dt:?}");
            let got = eval_all_modes(&label, &composite_graph, &bound);

            // Also check primary-only `g.decompose()` directly on sibling 0.
            if s_count == 2 {
                let b0 = Builder::for_tests();
                let x0 = b0
                    .slot_named(Slot::Activation, "x", TensorType::f32(vec![1, k]))
                    .unwrap();
                let w0 = b0
                    .constant(
                        "w0",
                        TensorType::new(weights[0].shape().to_vec(), weight_dt),
                    )
                    .unwrap();
                let w1 = b0
                    .constant(
                        "w1",
                        TensorType::new(weights[1].shape().to_vec(), weight_dt),
                    )
                    .unwrap();
                let bias0 = b0
                    .constant("b0", TensorType::new(vec![ns[0]], DType::BF16))
                    .unwrap();
                let mut p0 = b0.append_plan(0).unwrap();
                let s0 = p0
                    .equation(
                        OpKind::SiblingContraction {
                            kind: SiblingKind::Dense { weight: weight_dt },
                            prologue: None,
                            output: SiblingOutput::Separate {
                                epilogues: vec![Some(bias_add_region(DType::BF16)), None],
                            },
                            precision: OperandPrecision::Exact,
                        },
                        vec![
                            Atom::Value(x0.id()),
                            Atom::Value(w0.id()),
                            Atom::Value(w1.id()),
                            Atom::Value(bias0.id()),
                        ],
                    )
                    .unwrap();
                let _s1 = p0
                    .equation(
                        OpKind::SideOutput {
                            index: 0,
                            ty: TensorType::f32(vec![1, ns[1]]),
                        },
                        vec![Atom::Value(s0.id())],
                    )
                    .unwrap();
                p0.declare_result(s0).unwrap();
                let mut pr0 = b0.preflight_append(p0).unwrap();
                let o0 = b0.commit_append(&mut pr0).unwrap();
                let g0 = b0.finish(o0).unwrap();
                let m0 = HashMap::from([
                    (x0.id(), Value::Host(act_tensor.clone())),
                    (w0.id(), Value::Host(weights[0].clone())),
                    (w1.id(), Value::Host(weights[1].clone())),
                    (bias0.id(), Value::Host(biases[0].clone().unwrap())),
                ]);
                let direct0 = eval_all_modes("s0 direct", &g0, &m0);
                let decomp0 = eval_decomposition("s0", &g0, &m0);
                assert_bits_equal(&direct0, &decomp0, "Separate primary decompose()");
            }

            // Build independent primitive chain over the exact same tensors.
            let br = Builder::for_tests();
            let xr = br
                .slot_named(Slot::Activation, "x", TensorType::f32(vec![1, k]))
                .unwrap();
            let mut ref_bound: HashMap<ValueId, Value> =
                HashMap::from([(xr.id(), Value::Host(act_tensor))]);
            let mut ref_outs = Vec::with_capacity(s_count);
            for i in 0..s_count {
                let w = br
                    .constant(
                        &format!("w.{i}"),
                        TensorType::new(weights[i].shape().to_vec(), weight_dt),
                    )
                    .unwrap();
                ref_bound.insert(w.id(), Value::Host(weights[i].clone()));
                let wf = if weight_dt == DType::F32 {
                    w
                } else {
                    br.cast(w, DType::F32).unwrap()
                };
                let wt = br.transpose(wf, vec![1, 0]).unwrap();
                let mut prod = br.matmul(xr, wt).unwrap();
                if let Some(bt) = &biases[i] {
                    let bv = br
                        .constant(
                            &format!("b.{i}"),
                            TensorType::new(bt.shape().to_vec(), bt.dtype()),
                        )
                        .unwrap();
                    ref_bound.insert(bv.id(), Value::Host(bt.clone()));
                    let bf = if bt.dtype() == DType::F32 {
                        bv
                    } else {
                        br.cast(bv, DType::F32).unwrap()
                    };
                    let b_row = br.reshape(bf, vec![1, ns[i]]).unwrap();
                    prod = br.binary(ElementwiseBinOp::Add, prod, b_row).unwrap();
                }
                ref_outs.push(prod);
            }
            let ref_joined = br.concat(1, &ref_outs).unwrap();
            let ref_graph = br.finish(ref_joined).unwrap();
            let want = eval_all_modes(&format!("{label} ref"), &ref_graph, &ref_bound);
            assert_bits_equal(&got, &want, &label);
        }
    }
}

/// SC-001 (packed Separate): 2-, 3-, and 4-way packed `SiblingContraction` (`Q4_K` and `Q8_0`) with ragged `N_i`
/// and per-sibling epilogues match single-sibling `PackedContraction` + primitive epilogue chains bit for bit.
#[test]
fn separate_packed_2_3_4_way_sibling_contractions_match_single_siblings_to_bits() {
    let formats = [
        (
            WeightFormat::Q8_0,
            64usize,
            &[&[7usize, 3][..], &[6, 4, 2], &[5, 4, 3, 2]][..],
        ),
        (
            WeightFormat::Q4_K,
            256usize,
            &[&[5usize, 3][..], &[6, 3, 2], &[5, 4, 3, 2]][..],
        ),
    ];
    for (format, k, ns_cases) in formats {
        for ns in ns_cases {
            let s_count = ns.len();
            let act_tensor = HostTensor::f32(vec![1, k], f32_values(k, 401, 1.0));
            let payloads: Vec<Arc<PackedPayload>> = ns
                .iter()
                .enumerate()
                .map(|(i, &n)| packed_payload(format, [n, k], 500 + i as u64))
                .collect();
            let descriptors: Vec<PackedWeight> = payloads.iter().map(|p| p.weight()).collect();
            let biases: Vec<Option<HostTensor>> = ns
                .iter()
                .enumerate()
                .map(|(i, &n)| {
                    (i % 2 == 0)
                        .then(|| HostTensor::bf16(vec![n], bf16_words(n, 600 + i as u64, 0.25)))
                })
                .collect();
            let epilogues: Vec<Option<FusedRegion>> = biases
                .iter()
                .map(|b| b.as_ref().map(|_| bias_add_region(DType::BF16)))
                .collect();

            let b = Builder::for_tests();
            let x = b
                .slot_named(Slot::Activation, "x", TensorType::f32(vec![1, k]))
                .unwrap();
            let mut plan = b.append_plan(0).unwrap();
            let mut bound: HashMap<ValueId, Value> =
                HashMap::from([(x.id(), Value::Host(act_tensor.clone()))]);
            let mut operands = vec![Atom::Value(x.id())];
            for (i, payload) in payloads.iter().enumerate() {
                for (name, ty) in packed_source_constants(&format!("sib.{i}"), payload.weight()) {
                    let role = name.role();
                    let carrier = plan.input(name, ty, Storage::Const).unwrap();
                    bound.insert(
                        carrier.id(),
                        Value::Packed(PackedComponentRef::new(Arc::clone(payload), role)),
                    );
                    operands.push(Atom::Value(carrier.id()));
                }
            }
            for (i, bias) in biases.iter().enumerate() {
                if let Some(bt) = bias {
                    let bv = plan
                        .input(
                            format!("bias.{i}"),
                            TensorType::new(bt.shape().to_vec(), bt.dtype()),
                            Storage::Const,
                        )
                        .unwrap();
                    bound.insert(bv.id(), Value::Host(bt.clone()));
                    operands.push(Atom::Value(bv.id()));
                }
            }
            let primary = plan
                .equation(
                    OpKind::SiblingContraction {
                        kind: SiblingKind::Packed { descriptors },
                        prologue: None,
                        output: SiblingOutput::Separate { epilogues },
                        precision: OperandPrecision::Exact,
                    },
                    operands,
                )
                .unwrap();
            let mut all_outs = vec![primary.id()];
            for (side_idx, &n) in ns[1..].iter().enumerate() {
                let side = plan
                    .equation(
                        OpKind::SideOutput {
                            index: side_idx,
                            ty: TensorType::f32(vec![1, n]),
                        },
                        vec![Atom::Value(primary.id())],
                    )
                    .unwrap();
                all_outs.push(side.id());
            }
            let joined = plan
                .equation(
                    OpKind::Concat { axis: 1 },
                    all_outs.into_iter().map(Atom::Value).collect(),
                )
                .unwrap();
            plan.declare_result(joined).unwrap();
            let mut prep = b.preflight_append(plan).unwrap();
            let out = b.commit_append(&mut prep).unwrap();
            let composite_graph = b.finish(out).unwrap();
            let label = format!("packed Separate {s_count}-way {format:?}");
            let got = eval_all_modes(&label, &composite_graph, &bound);

            // Reference: S individual `PackedContraction` equations + optional BF16 bias adds.
            let br = Builder::for_tests();
            let xr = br
                .slot_named(Slot::Activation, "x", TensorType::f32(vec![1, k]))
                .unwrap();
            let mut pr = br.append_plan(0).unwrap();
            let mut ref_bound: HashMap<ValueId, Value> =
                HashMap::from([(xr.id(), Value::Host(act_tensor))]);
            let mut ref_outs = Vec::with_capacity(s_count);
            for (i, payload) in payloads.iter().enumerate() {
                let mut ops_i = vec![Atom::Value(xr.id())];
                for (name, ty) in packed_source_constants(&format!("ref.{i}"), payload.weight()) {
                    let role = name.role();
                    let carrier = pr.input(name, ty, Storage::Const).unwrap();
                    ref_bound.insert(
                        carrier.id(),
                        Value::Packed(PackedComponentRef::new(Arc::clone(payload), role)),
                    );
                    ops_i.push(Atom::Value(carrier.id()));
                }
                let mut prod = pr
                    .equation(
                        OpKind::PackedContraction {
                            descriptor: payload.weight(),
                            rows: ContractionRows::Blocks(1),
                            precision: OperandPrecision::Exact,
                        },
                        ops_i,
                    )
                    .unwrap();
                if let Some(bt) = &biases[i] {
                    let bv = pr
                        .input(
                            format!("rb.{i}"),
                            TensorType::new(bt.shape().to_vec(), bt.dtype()),
                            Storage::Const,
                        )
                        .unwrap();
                    ref_bound.insert(bv.id(), Value::Host(bt.clone()));
                    let bf = pr
                        .equation(OpKind::Cast { to: DType::F32 }, vec![Atom::Value(bv.id())])
                        .unwrap();
                    let b_row = pr
                        .equation(
                            OpKind::Reshape {
                                shape: vec![1, ns[i]],
                            },
                            vec![Atom::Value(bf.id())],
                        )
                        .unwrap();
                    prod = pr
                        .equation(
                            OpKind::Binary(ElementwiseBinOp::Add),
                            vec![Atom::Value(prod.id()), Atom::Value(b_row.id())],
                        )
                        .unwrap();
                }
                ref_outs.push(prod.id());
            }
            let ref_joined = pr
                .equation(
                    OpKind::Concat { axis: 1 },
                    ref_outs.into_iter().map(Atom::Value).collect(),
                )
                .unwrap();
            pr.declare_result(ref_joined).unwrap();
            let mut prepr = br.preflight_append(pr).unwrap();
            let outr = br.commit_append(&mut prepr).unwrap();
            let ref_graph = br.finish(outr).unwrap();
            let want = eval_all_modes(&format!("{label} ref"), &ref_graph, &ref_bound);
            assert_bits_equal(&got, &want, &label);
        }
    }
}

/// SC-001 (`Combined` mode): SwiGLU, GeGLU, biased SwiGLU, and 3-way combined sibling contractions over dense
/// (`F32`, `BF16`) and packed (`Q4_K`, `Q8_0`) weights match independently traced `ops::` chains and
/// `Graph::decompose()` bit for bit.
#[test]
fn combined_dense_and_packed_glu_and_3way_match_primitive_chains_to_bits() {
    let k_dense = 32usize;
    let n_dense = 24usize;
    for &weight_dt in &[DType::F32, DType::BF16] {
        let act = HostTensor::f32(vec![1, k_dense], f32_values(k_dense, 701, 1.0));
        let w0 = dense_weight([n_dense, k_dense], weight_dt, 702);
        let w1 = dense_weight([n_dense, k_dense], weight_dt, 703);
        let w2 = dense_weight([n_dense, k_dense], weight_dt, 704);
        let b0 = HostTensor::bf16(vec![n_dense], bf16_words(n_dense, 705, 0.2));
        let b1 = HostTensor::bf16(vec![n_dense], bf16_words(n_dense, 706, 0.2));

        // 1. SwiGLU, GeGLU, Biased SwiGLU (2-way) and 3-way combined DAG.
        type CaseFn = Box<dyn Fn(&Builder, &[poot_graph_ir::Traced]) -> poot_graph_ir::Traced>;
        let cases: Vec<(&str, usize, FusedRegion, Vec<HostTensor>, CaseFn)> = vec![
            (
                "swiglu",
                2,
                swiglu_region(),
                vec![act.clone(), w0.clone(), w1.clone()],
                Box::new(move |b, t| {
                    let wf0 = if weight_dt == DType::F32 {
                        t[1]
                    } else {
                        b.cast(t[1], DType::F32).unwrap()
                    };
                    let wf1 = if weight_dt == DType::F32 {
                        t[2]
                    } else {
                        b.cast(t[2], DType::F32).unwrap()
                    };
                    let g = b
                        .matmul(t[0], b.transpose(wf0, vec![1, 0]).unwrap())
                        .unwrap();
                    let u = b
                        .matmul(t[0], b.transpose(wf1, vec![1, 0]).unwrap())
                        .unwrap();
                    let g_act = ops::silu(b, g).unwrap();
                    b.binary(ElementwiseBinOp::Mul, g_act, u).unwrap()
                }),
            ),
            (
                "geglu",
                2,
                geglu_region(),
                vec![act.clone(), w0.clone(), w1.clone()],
                Box::new(move |b, t| {
                    let wf0 = if weight_dt == DType::F32 {
                        t[1]
                    } else {
                        b.cast(t[1], DType::F32).unwrap()
                    };
                    let wf1 = if weight_dt == DType::F32 {
                        t[2]
                    } else {
                        b.cast(t[2], DType::F32).unwrap()
                    };
                    let g = b
                        .matmul(t[0], b.transpose(wf0, vec![1, 0]).unwrap())
                        .unwrap();
                    let u = b
                        .matmul(t[0], b.transpose(wf1, vec![1, 0]).unwrap())
                        .unwrap();
                    let g_act = ops::gelu(b, g).unwrap();
                    b.binary(ElementwiseBinOp::Mul, g_act, u).unwrap()
                }),
            ),
            (
                "biased_swiglu",
                2,
                biased_swiglu_bf16_region(),
                vec![act.clone(), w0.clone(), w1.clone(), b0, b1],
                Box::new(move |b, t| {
                    let wf0 = if weight_dt == DType::F32 {
                        t[1]
                    } else {
                        b.cast(t[1], DType::F32).unwrap()
                    };
                    let wf1 = if weight_dt == DType::F32 {
                        t[2]
                    } else {
                        b.cast(t[2], DType::F32).unwrap()
                    };
                    let g = b
                        .matmul(t[0], b.transpose(wf0, vec![1, 0]).unwrap())
                        .unwrap();
                    let u = b
                        .matmul(t[0], b.transpose(wf1, vec![1, 0]).unwrap())
                        .unwrap();
                    let bg = b
                        .reshape(b.cast(t[3], DType::F32).unwrap(), vec![1, n_dense])
                        .unwrap();
                    let bu = b
                        .reshape(b.cast(t[4], DType::F32).unwrap(), vec![1, n_dense])
                        .unwrap();
                    let gp = b.binary(ElementwiseBinOp::Add, g, bg).unwrap();
                    let up = b.binary(ElementwiseBinOp::Add, u, bu).unwrap();
                    let ga = ops::silu(b, gp).unwrap();
                    b.binary(ElementwiseBinOp::Mul, ga, up).unwrap()
                }),
            ),
            (
                "three_way_dag",
                3,
                three_way_combined_region(),
                vec![act.clone(), w0, w1, w2],
                Box::new(move |b, t| {
                    let proj = |w| {
                        let wf = if weight_dt == DType::F32 {
                            w
                        } else {
                            b.cast(w, DType::F32).unwrap()
                        };
                        b.matmul(t[0], b.transpose(wf, vec![1, 0]).unwrap())
                            .unwrap()
                    };
                    let s0 = proj(t[1]);
                    let s1 = proj(t[2]);
                    let s2 = proj(t[3]);
                    let ga = ops::silu(b, s0).unwrap();
                    let prod = b.binary(ElementwiseBinOp::Mul, ga, s1).unwrap();
                    b.binary(ElementwiseBinOp::Add, prod, s2).unwrap()
                }),
            ),
        ];

        for (name, siblings, region, inputs, trace_fn) in cases {
            let label = format!("dense Combined {name} {weight_dt:?}");
            let (comp_g, comp_in) = super::composites::one_equation(
                OpKind::SiblingContraction {
                    kind: SiblingKind::Dense { weight: weight_dt },
                    prologue: None,
                    output: SiblingOutput::Combined { siblings, region },
                    precision: OperandPrecision::Exact,
                },
                &inputs,
            );
            let got = eval_all_modes(&label, &comp_g, &comp_in);
            let decomp = eval_decomposition(&label, &comp_g, &comp_in);
            let (ref_g, ref_in) = super::composites::graph_over(&inputs, trace_fn);
            let want = eval_all_modes(&format!("{label} ref"), &ref_g, &ref_in);
            assert_bits_equal(&got, &want, &label);
            assert_bits_equal(&decomp, &want, &format!("{label} decompose"));
        }
    }

    // Packed Combined SwiGLU and GeGLU on Q8_0 and Q4_K.
    for (format, k, n) in [
        (WeightFormat::Q8_0, 64usize, 6usize),
        (WeightFormat::Q4_K, 256, 5),
    ] {
        let act = HostTensor::f32(vec![1, k], f32_values(k, 801, 1.0));
        let p0 = packed_payload(format, [n, k], 802);
        let p1 = packed_payload(format, [n, k], 803);
        for (mode_name, region, is_gelu) in [
            ("swiglu", swiglu_region(), false),
            ("geglu", geglu_region(), true),
        ] {
            let b = Builder::for_tests();
            let x = b
                .slot_named(Slot::Activation, "x", TensorType::f32(vec![1, k]))
                .unwrap();
            let mut plan = b.append_plan(0).unwrap();
            let mut bound: HashMap<ValueId, Value> =
                HashMap::from([(x.id(), Value::Host(act.clone()))]);
            let mut operands = vec![Atom::Value(x.id())];
            for (i, payload) in [&p0, &p1].into_iter().enumerate() {
                for (cname, ty) in packed_source_constants(&format!("c.{i}"), payload.weight()) {
                    let role = cname.role();
                    let carrier = plan.input(cname, ty, Storage::Const).unwrap();
                    bound.insert(
                        carrier.id(),
                        Value::Packed(PackedComponentRef::new(Arc::clone(payload), role)),
                    );
                    operands.push(Atom::Value(carrier.id()));
                }
            }
            let comb = plan
                .equation(
                    OpKind::SiblingContraction {
                        kind: SiblingKind::Packed {
                            descriptors: vec![p0.weight(), p1.weight()],
                        },
                        prologue: None,
                        output: SiblingOutput::Combined {
                            siblings: 2,
                            region: region.clone(),
                        },
                        precision: OperandPrecision::Exact,
                    },
                    operands,
                )
                .unwrap();
            plan.declare_result(comb).unwrap();
            let mut prep = b.preflight_append(plan).unwrap();
            let out = b.commit_append(&mut prep).unwrap();
            let comp_g = b.finish(out).unwrap();
            let label = format!("packed Combined {mode_name} {format:?}");
            let got = eval_all_modes(&label, &comp_g, &bound);
            let decomp = eval_decomposition(&label, &comp_g, &bound);
            assert_bits_equal(&got, &decomp, &format!("{label} decompose"));

            // Reference: two standalone `PackedContraction`s followed by `Fused(region)` over `[g, u]`.
            let br = Builder::for_tests();
            let xr = br
                .slot_named(Slot::Activation, "x", TensorType::f32(vec![1, k]))
                .unwrap();
            let mut pr = br.append_plan(0).unwrap();
            let mut rbound: HashMap<ValueId, Value> =
                HashMap::from([(xr.id(), Value::Host(act.clone()))]);
            let mut heads = Vec::new();
            for (i, payload) in [&p0, &p1].into_iter().enumerate() {
                let mut ops_i = vec![Atom::Value(xr.id())];
                for (cname, ty) in packed_source_constants(&format!("r.{i}"), payload.weight()) {
                    let role = cname.role();
                    let carrier = pr.input(cname, ty, Storage::Const).unwrap();
                    rbound.insert(
                        carrier.id(),
                        Value::Packed(PackedComponentRef::new(Arc::clone(payload), role)),
                    );
                    ops_i.push(Atom::Value(carrier.id()));
                }
                let h = pr
                    .equation(
                        OpKind::PackedContraction {
                            descriptor: payload.weight(),
                            rows: ContractionRows::Blocks(1),
                            precision: OperandPrecision::Exact,
                        },
                        ops_i,
                    )
                    .unwrap();
                heads.push(h.id());
            }
            let tail = pr
                .equation(
                    OpKind::Fused(if is_gelu {
                        geglu_region()
                    } else {
                        swiglu_region()
                    }),
                    vec![Atom::Value(heads[0]), Atom::Value(heads[1])],
                )
                .unwrap();
            pr.declare_result(tail).unwrap();
            let mut prepr = br.preflight_append(pr).unwrap();
            let outr = br.commit_append(&mut prepr).unwrap();
            let ref_g = br.finish(outr).unwrap();
            let want = eval_all_modes(&format!("{label} ref"), &ref_g, &rbound);
            assert_bits_equal(&got, &want, &label);
        }
    }
}
