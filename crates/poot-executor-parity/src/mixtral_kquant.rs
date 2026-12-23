//! Mixtral-shaped routed-expert MoE parity for packed `Q4_K` and `Q5_K` weights (POOT-135).
//!
//! Exercises real device execution of the landed `Q4_K` and `Q5_K` indexed GEMV (decode `M = 1`
//! token) and grouped register-tiled MoE (multi-token prefill/re-prefill `M > 1`) kernel bodies
//! through the shared executor contract, with:
//! - real top-k router selection (`poot_blocks::moe::moe_grouped_prep`, `E = 8`, `top_k = 2`),
//!   covering experts selected multiple times (spanning multiple tiles and partial tiles) and
//!   experts with zero tokens,
//! - repeat dispatch across consecutive steps with varying inputs and complementary router
//!   selections on the same compiled plan and executable, including an exact repeat of step 0
//!   checked bit for bit to rule out stale scratch or state reuse,
//! - comparison against both `poot-eval`'s CPU oracle and an independent `f64` reference built
//!   directly from `poot-quant`'s `PackedPayload::decode_row`, within a tight tolerance,
//! - live mutation checks proving that a wrong expert index and a mutated super-block quant scale
//!   both fail the oracle check by a wide margin.

use std::sync::Arc;

use poot_blocks::moe::moe_grouped_prep;
use poot_eval::test_support::StepFixture;
use poot_eval::test_support::weight_map_oracle::oracle_for;
use poot_executor::{Executor, NoSync};
use poot_graph_ir::test_support::packed_graphs::{PackedExpertStack, packed_indexed_linear};
use poot_graph_ir::{
    Builder, ElementwiseBinOp, Graph, MatmulPrecision, OpKind, RedOp, Slot, TensorType, ops,
};
use poot_graph_plan::{IndexedRows, KernelChoice, Target, staged::StagedProgram};
use poot_kernelgen::{
    ContractionSpec, KernelRequest, PackedContraction, PackedRows, Schedule, SiblingGemvMode,
    SiblingGemvSpec, SiblingGemvWeights,
};
use poot_quant::weights::{DenseWeight, WeightEntry, WeightStore};
use poot_quant::{
    OperandRole, OperandStorage, PackedPayload, PackedWeight, SourceRole, StoredBytes, WeightFormat,
};
use poot_tensor::{DType, HostTensor};
use poot_weights::{ExpertProj, MoeRole, WeightId, WeightRole};

use crate::{BoundStep, Fixture, Policy, fixture_weights, staged_under};

/// Mixtral-8x7B routing topology: 8 experts, top-2 active per token.
const EXPERTS: usize = 8;
const TOP_K: usize = 2;

/// Hidden width (`256` = one K-quant super-block) and per-expert intermediate width (`512` = two
/// K-quant super-blocks), so `gate`/`up` contract across 1 super-block and `down` contracts across
/// 2 super-blocks.
const HIDDEN: usize = 256;
const INTER: usize = 512;

/// Multi-token prefill length: `36` tokens produce `72` routed rows, letting one expert exceed 32
/// rows (multiple full tiles plus a partial tail) while leaving other experts with zero tokens.
const PREFILL_TOKENS: usize = 36;

/// Target decoded weight peak, matching trained-model weight magnitude so the 3-projection SwiGLU
/// MoE chain produces O(1) outputs without overflow or cancellation.
const WEIGHT_PEAK: f32 = 0.25;

/// Tight parity bound for exact f32 K-quant MoE execution against both the `poot-eval` oracle and
/// the independent `f64` dequant reference.
const EXACT_ORACLE_TOLERANCE: f32 = 1e-4;

/// Minimum unit-floor error a mutation (wrong expert index or doubled quant scale) must exceed so
/// the mutation check proves strong sensitivity.
const MUTATION_MIN_ERROR: f32 = 1e-2;

/// Minimum signal magnitude required in every oracle output so a degenerate zero output cannot pass.
const MIN_ORACLE_SIGNAL: f32 = 0.1;

const GATE_STACK: WeightId = WeightId::layer(0, WeightRole::Moe(MoeRole::Stack(ExpertProj::Gate)));
const UP_STACK: WeightId = WeightId::layer(0, WeightRole::Moe(MoeRole::Stack(ExpertProj::Up)));
const DOWN_STACK: WeightId = WeightId::layer(0, WeightRole::Moe(MoeRole::Stack(ExpertProj::Down)));

/// Measured worst-case device errors across all repeat steps for one Mixtral K-quant parity run.
#[derive(Clone, Copy, Debug)]
pub struct MixtralKquantReport {
    /// Worst absolute error against `poot-eval`'s CPU oracle across all steps.
    pub max_abs_err: f32,
    /// Worst unit-floor relative error (`|got - want| / max(|want|, 1)`) against `poot-eval`.
    pub max_rel_err: f32,
    /// Worst absolute error against the independent `f64` `PackedPayload::decode_row` reference.
    pub max_f64_abs_err: f32,
    /// Worst unit-floor relative error against the independent `f64` reference.
    pub max_f64_rel_err: f32,
}

/// Deterministic xorshift64 byte stream exercising all bit patterns of quantized code and scale fields.
fn random_bytes(len: usize, seed: u64) -> Vec<u8> {
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15) | 1;
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state as u8
        })
        .collect()
}

/// Deterministic `f32` vector in `[-scale, scale)`.
fn signed_fill(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15) | 1;
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (((state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0) * scale
        })
        .collect()
}

/// Real-magnitude `Q4_K` or `Q5_K` payload of `[out, k]` with random codes/sub-scales/high-bits
/// and finite F16 `d` and `dmin` super-block factors sized so decoded weights span both signs
/// within `[-WEIGHT_PEAK, WEIGHT_PEAK]`.
fn kquant_payload(format: WeightFormat, shape: [usize; 2], seed: u64) -> Arc<PackedPayload> {
    let max_q = match format {
        WeightFormat::Q4_K => 15.0f32,
        WeightFormat::Q5_K => 31.0f32,
        other => panic!("expected Q4_K or Q5_K, got {other:?}"),
    };
    let weight = PackedWeight::try_new(format, shape).expect("valid K-quant shape");
    let OperandStorage::Blocks(layout) = format.descriptor().storage else {
        unreachable!("{format:?} uses block storage");
    };
    let d_byte = (layout
        .field(OperandRole::Scale)
        .expect("K-quant has Scale")
        .field
        .pieces[0]
        .layout
        .bit(0)
        / 8) as usize;
    let dmin_byte = (layout
        .field(OperandRole::Min)
        .expect("K-quant has Min")
        .field
        .pieces[0]
        .layout
        .bit(0)
        / 8) as usize;

    let mut bytes = random_bytes(weight.source_bytes(SourceRole::Blocks), seed);
    let max_code = max_q * 63.0;
    for (block_idx, block) in bytes.chunks_mut(layout.bytes).enumerate() {
        let mix = seed ^ (block_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let u_d = (random_bytes(1, mix | 1)[0] as f32) / 256.0;
        let u_m = (random_bytes(1, mix.wrapping_add(17) | 1)[0] as f32) / 256.0;
        let d = (WEIGHT_PEAK / max_code) * (0.5 + 0.5 * u_d);
        let dmin = (0.5 * WEIGHT_PEAK / 63.0) * (0.5 + 0.5 * u_m);
        block[d_byte..d_byte + 2].copy_from_slice(&poot_tensor::float::f32_to_f16(d).to_le_bytes());
        block[dmin_byte..dmin_byte + 2]
            .copy_from_slice(&poot_tensor::float::f32_to_f16(dmin).to_le_bytes());
    }
    Arc::new(
        PackedPayload::try_new(weight, [(SourceRole::Blocks, StoredBytes::from(bytes))])
            .expect("admitted K-quant payload"),
    )
}

/// Clone `owner` with every super-block's F16 `d` scale doubled (`2.0 * d`) for the quant-scale
/// mutation check.
fn mutate_quant_scale(owner: &PackedPayload) -> Arc<PackedPayload> {
    let format = owner.weight().format();
    let OperandStorage::Blocks(layout) = format.descriptor().storage else {
        unreachable!("{format:?} uses block storage");
    };
    let d_byte = (layout
        .field(OperandRole::Scale)
        .expect("K-quant has Scale")
        .field
        .pieces[0]
        .layout
        .bit(0)
        / 8) as usize;
    let mut bytes = owner.bytes(SourceRole::Blocks).to_vec();
    for block in bytes.chunks_mut(layout.bytes) {
        let raw = u16::from_le_bytes([block[d_byte], block[d_byte + 1]]);
        let doubled = poot_tensor::float::f16_to_f32(raw) * 2.0;
        block[d_byte..d_byte + 2]
            .copy_from_slice(&poot_tensor::float::f32_to_f16(doubled).to_le_bytes());
    }
    Arc::new(
        PackedPayload::try_new(
            owner.weight(),
            [(SourceRole::Blocks, StoredBytes::from(bytes))],
        )
        .expect("mutated K-quant payload stays admitted"),
    )
}

/// Checkpoint-oriented `[EXPERTS, HIDDEN]` router weight with a small dense background and strong
/// per-expert diagonal features so real `x @ router_w^T` logits stay well-separated across CPU and
/// GPU rounding.
fn router_weight_values(seed: u64) -> Vec<f32> {
    let mut values = signed_fill(EXPERTS * HIDDEN, seed, 0.04);
    for e in 0..EXPERTS {
        values[e * HIDDEN + e] = 2.0;
    }
    values
}

/// Build an activation batch `[pairs.len(), HIDDEN]` whose real `x @ router_w^T` top-2 selection
/// deterministically picks `pairs[t] = (first, second)` for each token `t`.
fn step_activations(pairs: &[(usize, usize)], seed: u64) -> Vec<f32> {
    let tokens = pairs.len();
    let mut x = signed_fill(tokens * HIDDEN, seed, 0.8);
    for (t, &(first, second)) in pairs.iter().enumerate() {
        assert_ne!(first, second, "top-2 target experts must be distinct");
        assert!(first < EXPERTS && second < EXPERTS);
        let row = &mut x[t * HIDDEN..(t + 1) * HIDDEN];
        for slot in &mut row[..EXPERTS] {
            *slot = -0.3;
        }
        row[first] = 2.5;
        row[second] = 1.6;
    }
    x
}

/// Shuffled prefill expert-pair schedule for one step, covering repeated experts, multi-tile
/// counts, sub-tile counts, and zero-token experts.
fn prefill_pairs(groups: &[(usize, usize, usize)], stride: usize) -> Vec<(usize, usize)> {
    let mut flat = Vec::with_capacity(PREFILL_TOKENS);
    for &(count, first, second) in groups {
        for _ in 0..count {
            flat.push((first, second));
        }
    }
    assert_eq!(flat.len(), PREFILL_TOKENS);
    // Permute token order so router outputs are unsorted and `ExpertGroup` must reorder rows.
    (0..PREFILL_TOKENS)
        .map(|i| flat[(i * stride) % PREFILL_TOKENS])
        .collect()
}

/// Mixtral-shaped MoE bundle holding the traced graph, packed expert owners, router weights, and
/// repeat step inputs.
struct MixtralBundle {
    fixture: Fixture,
    router_w: Vec<f32>,
    gate_owners: Vec<Arc<PackedPayload>>,
    up_owners: Vec<Arc<PackedPayload>>,
    down_owners: Vec<Arc<PackedPayload>>,
    step_x: Vec<Vec<f32>>,
    expected_pairs: Vec<Vec<(usize, usize)>>,
}

fn build_store(
    router_w: &[f32],
    gate_owners: &[Arc<PackedPayload>],
    up_owners: &[Arc<PackedPayload>],
    down_owners: &[Arc<PackedPayload>],
) -> WeightStore {
    let mut builder = WeightStore::builder();
    let router_bytes: Vec<u8> = router_w.iter().flat_map(|v| v.to_le_bytes()).collect();
    builder
        .insert(
            "router.weight",
            WeightEntry::Dense(
                DenseWeight::try_new(
                    DType::F32,
                    vec![EXPERTS, HIDDEN],
                    StoredBytes::from(router_bytes),
                )
                .expect("router dense weight"),
            ),
        )
        .unwrap();
    for (stack, owners) in [
        (GATE_STACK, gate_owners),
        (UP_STACK, up_owners),
        (DOWN_STACK, down_owners),
    ] {
        let prefix = stack.const_name();
        for (e, owner) in owners.iter().enumerate() {
            builder
                .insert(
                    format!("{prefix}.{e}"),
                    WeightEntry::Packed(Arc::clone(owner)),
                )
                .unwrap();
        }
    }
    builder.build()
}

/// Build the Mixtral-shaped routed-expert MoE graph (`router -> TopKSoftmax -> split gate/up
/// SwiGLU -> down -> weighted sum over top-k`) for `tokens` tokens and packed `format`.
fn build_mixtral_graph(
    tokens: usize,
    gate_desc: PackedWeight,
    up_desc: PackedWeight,
    down_desc: PackedWeight,
) -> Graph {
    let b = Builder::for_tests();
    let x = b
        .slot_named(Slot::Activation, "x", TensorType::f32(vec![tokens, HIDDEN]))
        .unwrap();
    let router_w = b
        .constant("router.weight", TensorType::f32(vec![EXPERTS, HIDDEN]))
        .unwrap();
    let router_t = b.transpose(router_w, vec![1, 0]).unwrap();
    let logits = b.matmul(x, router_t).unwrap();
    let (x_flat, idx_flat, gate_flat) =
        moe_grouped_prep(&b, x, logits, EXPERTS, TOP_K).expect("Mixtral top-k routing");

    let gate_table = PackedExpertStack {
        stack: GATE_STACK,
        descriptor: gate_desc,
        experts: EXPERTS,
    };
    let up_table = PackedExpertStack {
        stack: UP_STACK,
        descriptor: up_desc,
        experts: EXPERTS,
    };
    let down_table = PackedExpertStack {
        stack: DOWN_STACK,
        descriptor: down_desc,
        experts: EXPERTS,
    };

    let gate = packed_indexed_linear(&b, x_flat, idx_flat, &gate_table).unwrap();
    let up = packed_indexed_linear(&b, x_flat, idx_flat, &up_table).unwrap();
    let hidden = ops::swiglu(&b, gate, up).unwrap();
    let down = packed_indexed_linear(&b, hidden, idx_flat, &down_table).unwrap();

    let rows = tokens * TOP_K;
    let weighted = b
        .binary(
            ElementwiseBinOp::Mul,
            down,
            b.reshape(gate_flat, vec![rows, 1]).unwrap(),
        )
        .unwrap();
    let per_token = b.reshape(weighted, vec![tokens, TOP_K, HIDDEN]).unwrap();
    let out = b.reduce(RedOp::Sum, per_token, 1, false).unwrap();
    b.finish(out).unwrap()
}

fn build_bundle(
    name: &'static str,
    format: WeightFormat,
    tokens: usize,
    pair_steps: Vec<Vec<(usize, usize)>>,
    seed_base: u64,
) -> MixtralBundle {
    let router_w = router_weight_values(seed_base);
    let gate_owners: Vec<Arc<PackedPayload>> = (0..EXPERTS)
        .map(|e| kquant_payload(format, [INTER, HIDDEN], seed_base + 100 + 13 * e as u64))
        .collect();
    let up_owners: Vec<Arc<PackedPayload>> = (0..EXPERTS)
        .map(|e| kquant_payload(format, [INTER, HIDDEN], seed_base + 300 + 17 * e as u64))
        .collect();
    let down_owners: Vec<Arc<PackedPayload>> = (0..EXPERTS)
        .map(|e| kquant_payload(format, [HIDDEN, INTER], seed_base + 500 + 19 * e as u64))
        .collect();

    let graph = build_mixtral_graph(
        tokens,
        gate_owners[0].weight(),
        up_owners[0].weight(),
        down_owners[0].weight(),
    );
    let x_key = graph
        .inputs()
        .iter()
        .copied()
        .find(|&id| graph.meta(id).slot_key().is_some())
        .and_then(|id| graph.meta(id).slot_key().cloned())
        .expect("activation slot key");

    let step_x: Vec<Vec<f32>> = pair_steps
        .iter()
        .enumerate()
        .map(|(step_idx, pairs)| {
            // The final step repeats step 0's exact input bytes to verify clean replay.
            if step_idx + 1 == pair_steps.len() && pairs == &pair_steps[0] {
                step_activations(&pair_steps[0], seed_base + 900)
            } else {
                step_activations(pairs, seed_base + 900 + 31 * step_idx as u64)
            }
        })
        .collect();
    let steps: Vec<Vec<StepFixture>> = step_x
        .iter()
        .map(|x_vals| {
            vec![StepFixture {
                key: x_key.clone(),
                tensor: HostTensor::f32(vec![tokens, HIDDEN], x_vals.clone()),
            }]
        })
        .collect();
    let store = build_store(&router_w, &gate_owners, &up_owners, &down_owners);
    MixtralBundle {
        fixture: Fixture {
            name,
            graph,
            store,
            steps,
        },
        router_w,
        gate_owners,
        up_owners,
        down_owners,
        step_x,
        expected_pairs: pair_steps,
    }
}

fn decode_bundle(format: WeightFormat) -> MixtralBundle {
    let (name, seed) = match format {
        WeightFormat::Q4_K => ("mixtral_q4_k_decode", 1041),
        WeightFormat::Q5_K => ("mixtral_q5_k_decode", 1051),
        other => panic!("expected Q4_K or Q5_K, got {other:?}"),
    };
    let pair_steps = vec![
        vec![(1, 4)],
        vec![(6, 2)],
        vec![(0, 7)],
        vec![(3, 5)],
        vec![(1, 4)],
    ];
    build_bundle(name, format, 1, pair_steps, seed)
}

fn prefill_bundle(format: WeightFormat) -> MixtralBundle {
    let (name, seed) = match format {
        WeightFormat::Q4_K => ("mixtral_q4_k_prefill", 2041),
        WeightFormat::Q5_K => ("mixtral_q5_k_prefill", 2051),
        other => panic!("expected Q4_K or Q5_K, got {other:?}"),
    };
    let step0 = prefill_pairs(&[(19, 0, 1), (9, 0, 3), (5, 0, 4), (2, 0, 6), (1, 4, 0)], 7);
    let step1 = prefill_pairs(&[(20, 2, 5), (15, 2, 7), (1, 5, 7)], 11);
    let step2 = prefill_pairs(&[(17, 2, 0), (11, 4, 6), (5, 6, 0), (3, 4, 2)], 5);
    let step3 = step0.clone();
    build_bundle(
        name,
        format,
        PREFILL_TOKENS,
        vec![step0, step1, step2, step3],
        seed,
    )
}

/// Decoded `f32` matrices for all `EXPERTS` of a bundle, decoded once via
/// `PackedPayload::decode_row` so repeat steps and mutation checks do not re-decode the same
/// packed blocks.
struct DecodedExperts {
    gate: Vec<Vec<f32>>,
    up: Vec<Vec<f32>>,
    down: Vec<Vec<f32>>,
}

impl DecodedExperts {
    fn from_bundle(bundle: &MixtralBundle) -> Self {
        let decode_matrix =
            |owners: &[Arc<PackedPayload>], rows: usize, cols: usize| -> Vec<Vec<f32>> {
                owners
                    .iter()
                    .map(|owner| {
                        let mut mat = vec![0.0f32; rows * cols];
                        for r in 0..rows {
                            owner
                                .decode_row(r, &mut mat[r * cols..(r + 1) * cols])
                                .expect("decode_row");
                        }
                        mat
                    })
                    .collect()
            };
        Self {
            gate: decode_matrix(&bundle.gate_owners, INTER, HIDDEN),
            up: decode_matrix(&bundle.up_owners, INTER, HIDDEN),
            down: decode_matrix(&bundle.down_owners, HIDDEN, INTER),
        }
    }
}

/// Independent `f64` Mixtral MoE reference directly evaluating each selected expert from the
/// `PackedPayload::decode_row` weights, returning `(output_f32, selected_pairs_per_token)`.
/// When `expert_shift != 0`, shifts every selected expert id by `expert_shift (mod EXPERTS)` to
/// test wrong-expert mutation sensitivity.
fn independent_f64_reference(
    router_w: &[f32],
    decoded: &DecodedExperts,
    x: &[f32],
    expert_shift: usize,
) -> (Vec<f32>, Vec<(usize, usize)>) {
    let matvec = |w: &[f32], v: &[f64], rows: usize, cols: usize| -> Vec<f64> {
        (0..rows)
            .map(|r| {
                let row = &w[r * cols..(r + 1) * cols];
                row.iter()
                    .zip(v)
                    .map(|(&wij, &vj)| f64::from(wij) * vj)
                    .sum::<f64>()
            })
            .collect()
    };

    let (token_rows, remainder) = x.as_chunks::<HIDDEN>();
    assert!(
        remainder.is_empty(),
        "activations must be a multiple of HIDDEN"
    );
    let mut out = Vec::with_capacity(x.len());
    let mut selected_pairs = Vec::with_capacity(token_rows.len());
    for token in token_rows {
        let v: Vec<f64> = token.iter().map(|&val| f64::from(val)).collect();
        let logits = matvec(router_w, &v, EXPERTS, HIDDEN);
        let mut order: Vec<usize> = (0..EXPERTS).collect();
        order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
        let top = [order[0], order[1]];
        selected_pairs.push((top[0], top[1]));

        let max_logit = logits[top[0]];
        let exps = [
            (logits[top[0]] - max_logit).exp(),
            (logits[top[1]] - max_logit).exp(),
        ];
        let denom = exps[0] + exps[1];
        let weights = [exps[0] / denom, exps[1] / denom];

        let mut acc = vec![0.0f64; HIDDEN];
        for (slot, &expert_id) in top.iter().enumerate() {
            let e = (expert_id + expert_shift) % EXPERTS;
            let g = matvec(&decoded.gate[e], &v, INTER, HIDDEN);
            let u = matvec(&decoded.up[e], &v, INTER, HIDDEN);
            let h: Vec<f64> = g
                .iter()
                .zip(&u)
                .map(|(&gv, &uv)| (gv / (1.0 + (-gv).exp())) * uv)
                .collect();
            let d = matvec(&decoded.down[e], &h, HIDDEN, INTER);
            for (dst, dv) in acc.iter_mut().zip(d) {
                *dst += weights[slot] * dv;
            }
        }
        out.extend(acc.into_iter().map(|val| val as f32));
    }
    (out, selected_pairs)
}

/// Verify the router's actual selections match the planned distribution invariants (repeated
/// experts, multi-tile counts, zero-token experts, complementary subsets across steps).
fn assert_routing_invariants(
    label: &str,
    is_prefill: bool,
    step_pairs: &[Vec<(usize, usize)>],
    expected_pairs: &[Vec<(usize, usize)>],
) {
    assert_eq!(
        step_pairs, expected_pairs,
        "{label}: router selections drifted from expected deterministic top-2 pairs"
    );
    let mut ever_active = [false; EXPERTS];
    let mut ever_zero = [false; EXPERTS];
    for (step_idx, pairs) in step_pairs.iter().enumerate() {
        let mut counts = [0usize; EXPERTS];
        for &(a, b) in pairs {
            assert_ne!(a, b, "{label} step {step_idx}: duplicate expert in top-2");
            counts[a] += 1;
            counts[b] += 1;
        }
        let zero_experts = counts.iter().filter(|&&c| c == 0).count();
        assert!(
            zero_experts >= 2,
            "{label} step {step_idx}: expected >= 2 zero-token experts, got counts {counts:?}"
        );
        if is_prefill {
            let max_count = counts.iter().copied().max().unwrap_or(0);
            assert!(
                max_count > 16,
                "{label} step {step_idx}: expected repeated expert spanning > 16 rows, got {counts:?}"
            );
            if step_idx == 0 {
                assert!(
                    max_count > 32,
                    "{label} step 0: expected an expert > 32 rows (multi-tile + tail), got {counts:?}"
                );
                assert!(
                    counts.iter().any(|&c| (1..16).contains(&c)),
                    "{label} step 0: expected a sub-tile expert (1..16 rows), got {counts:?}"
                );
            }
        }
        for e in 0..EXPERTS {
            if counts[e] > 0 {
                ever_active[e] = true;
            } else {
                ever_zero[e] = true;
            }
        }
    }
    assert!(
        ever_active.iter().all(|&v| v),
        "{label}: expected every expert selected across repeat steps, active={ever_active:?}"
    );
    assert!(
        ever_zero.iter().all(|&v| v),
        "{label}: expected every expert to have 0 tokens in at least one step, zero={ever_zero:?}"
    );
}

/// Assert the compiled program took the expected MoE execution path (indexed GEMV for decode,
/// `ExpertGroup` + tiled indexed contraction for prefill) with zero escaped `PackedDequant`.
fn assert_compiled_moe_path(
    label: &str,
    format: WeightFormat,
    program: &StagedProgram,
    expect_grouped: bool,
) {
    let stages: Vec<_> = program.stages().collect();
    assert_eq!(stages.len(), 1, "{label}: expected one single-device stage");
    let stage = stages[0].2;
    let escaped_dequant = stage
        .graph()
        .eqns()
        .iter()
        .filter(|eqn| matches!(eqn.op, OpKind::PackedDequant { .. }))
        .count();
    assert_eq!(
        escaped_dequant, 0,
        "{label}: PackedDequant must never escape into the compiled plan"
    );

    let expert_groups = stage
        .planned()
        .filter(|(eqn, _)| {
            matches!(
                eqn.op,
                OpKind::ExpertGroup {
                    experts: EXPERTS,
                    ..
                }
            )
        })
        .count();

    let mut gemv_projections = 0usize;
    let mut tiled_projections = 0usize;
    for (eqn, _) in stage.planned() {
        match stage.kernel_choice(eqn) {
            KernelChoice::Generated(KernelRequest::Contraction(ContractionSpec::Packed(
                PackedContraction {
                    format: chosen_fmt,
                    rows: PackedRows::Indexed,
                    schedule,
                    ..
                },
            ))) => {
                assert_eq!(*chosen_fmt, format, "{label}: wrong packed format planned");
                match schedule {
                    Schedule::Gemv { .. } => gemv_projections += 1,
                    Schedule::RegisterTiled { .. } | Schedule::FragmentTiled { .. } => {
                        tiled_projections += 1;
                    }
                }
            }
            KernelChoice::Generated(KernelRequest::Contraction(ContractionSpec::SiblingGemv(
                SiblingGemvSpec {
                    weights:
                        SiblingGemvWeights::Packed(chosen_fmt)
                        | SiblingGemvWeights::PackedIndexed {
                            format: chosen_fmt, ..
                        },
                    mode: SiblingGemvMode::Combined { siblings, .. },
                    schedule: Schedule::Gemv { .. },
                    ..
                },
            ))) => {
                assert_eq!(*chosen_fmt, format, "{label}: wrong sibling format planned");
                gemv_projections += *siblings;
            }
            KernelChoice::Generated(KernelRequest::Contraction(ContractionSpec::SiblingTiled(
                poot_kernelgen::SiblingTiledSpec {
                    weights:
                        poot_kernelgen::SiblingTiledWeights::PackedIndexed {
                            format: chosen_fmt, ..
                        },
                    schedule: Schedule::RegisterTiled { .. } | Schedule::FragmentTiled { .. },
                    ns,
                    ..
                },
            ))) => {
                assert_eq!(
                    *chosen_fmt, format,
                    "{label}: wrong sibling tiled format planned"
                );
                tiled_projections += ns.len();
            }
            _ => {}
        }
    }

    if expect_grouped {
        assert_eq!(
            expert_groups, 1,
            "{label}: prefill must emit one ExpertGroup for the 3 routed projections"
        );
        assert_eq!(
            tiled_projections, 3,
            "{label}: prefill must tile all 3 packed indexed projections (gate, up, down)"
        );
        assert_eq!(
            gemv_projections, 0,
            "{label}: prefill must not fall back to indexed GEMV"
        );
    } else {
        assert_eq!(
            expert_groups, 0,
            "{label}: decode must not emit ExpertGroup"
        );
        assert_eq!(
            gemv_projections, 3,
            "{label}: decode must run indexed GEMV (or SiblingGemv) for all 3 projections"
        );
        assert_eq!(
            tiled_projections, 0,
            "{label}: decode must not run grouped tiled contractions"
        );
    }
}

/// Run a single step on `exec` using a mutated store where the first selected expert's `gate`
/// super-block `d` scales are doubled, and prove the oracle check rejects the device output.
fn assert_quant_scale_mutation_fails_on_device(
    exec: &mut dyn Executor,
    target: Target,
    bundle: &MixtralBundle,
    policy: Policy,
    selected_expert: usize,
    unmutated_oracle: &[f32],
    tolerance: f32,
) {
    let mut mutated_gate = bundle.gate_owners.clone();
    mutated_gate[selected_expert] = mutate_quant_scale(&mutated_gate[selected_expert]);
    let mutated_fixture = Fixture {
        name: bundle.fixture.name,
        graph: bundle.fixture.graph.clone(),
        store: build_store(
            &bundle.router_w,
            &mutated_gate,
            &bundle.up_owners,
            &bundle.down_owners,
        ),
        steps: vec![bundle.fixture.steps[0].clone()],
    };
    let program = staged_under(exec, &mutated_fixture, target, policy);
    let exe = exec
        .load_weights(
            Arc::new(mutated_fixture.store.clone()),
            fixture_weights(&mutated_fixture),
            None,
        )
        .expect("load mutated weights");
    let entry = exec.add_entry(exe, &program).expect("add mutated entry");
    let got = exec
        .step(
            exe,
            entry,
            &BoundStep::new(&mutated_fixture.graph, &mutated_fixture.steps[0])
                .expect("bind mutated step")
                .inputs(),
            &mut NoSync,
        )
        .expect("step mutated weights")
        .to_host()
        .expect("read mutated output");
    exec.unload(exe).expect("unload mutated weights");

    let got_f32 = got.as_f32().expect("f32 mutated output");
    let err = poot_test_util::max_unit_floor_error(got_f32, unmutated_oracle);
    assert!(
        poot_test_util::check_close_unit_floor(got_f32, unmutated_oracle, tolerance).is_err()
            && err > MUTATION_MIN_ERROR,
        "{}: doubling expert {selected_expert}'s quant scale must fail the oracle check (got err {err:.3e}, tol {tolerance:.3e})",
        bundle.fixture.name
    );
}

fn run_mixtral_kquant_parity(
    exec: &mut dyn Executor,
    target: Target,
    format: WeightFormat,
    bundle: &MixtralBundle,
    policy: Policy,
    expect_grouped: bool,
) -> MixtralKquantReport {
    let label = bundle.fixture.name;
    let program = staged_under(exec, &bundle.fixture, target, policy);
    assert_compiled_moe_path(label, format, &program, expect_grouped);

    let tolerance = program
        .numerics_class()
        .tolerance()
        .min(EXACT_ORACLE_TOLERANCE);
    let exe = exec
        .load_weights(
            Arc::new(bundle.fixture.store.clone()),
            fixture_weights(&bundle.fixture),
            None,
        )
        .expect("load Mixtral K-quant weights");
    let entry = exec.add_entry(exe, &program).expect("add Mixtral entry");

    let decoded = DecodedExperts::from_bundle(bundle);
    let mut eval_oracle = oracle_for(&bundle.fixture.graph, &bundle.fixture.store);
    let mut step_outputs: Vec<Vec<f32>> = Vec::with_capacity(bundle.fixture.steps.len());
    let mut step_pairs: Vec<Vec<(usize, usize)>> = Vec::with_capacity(bundle.fixture.steps.len());
    let mut step0_oracle: Vec<f32> = Vec::new();
    let mut max_abs_err = 0.0f32;
    let mut max_rel_err = 0.0f32;
    let mut max_f64_abs_err = 0.0f32;
    let mut max_f64_rel_err = 0.0f32;

    for (step_idx, step) in bundle.fixture.steps.iter().enumerate() {
        let got_tensor = exec
            .step(
                exe,
                entry,
                &BoundStep::new(&bundle.fixture.graph, step)
                    .expect("bind step")
                    .inputs(),
                &mut NoSync,
            )
            .unwrap_or_else(|e| panic!("{label} step {step_idx}: step failed: {e}"))
            .to_host()
            .unwrap_or_else(|e| panic!("{label} step {step_idx}: read failed: {e}"));
        let got = got_tensor.as_f32().expect("f32 device output");

        let want_tensor = eval_oracle(step);
        let want = want_tensor.as_f32().expect("f32 eval oracle");
        let (f64_want, pairs) =
            independent_f64_reference(&bundle.router_w, &decoded, &bundle.step_x[step_idx], 0);

        let signal = poot_test_util::max_abs_error(want, &vec![0.0f32; want.len()]);
        assert!(
            signal > MIN_ORACLE_SIGNAL,
            "{label} step {step_idx}: oracle signal {signal:.3e} below floor {MIN_ORACLE_SIGNAL:.3e}"
        );

        let abs_err = poot_test_util::max_abs_error(got, want);
        let rel_err = poot_test_util::max_unit_floor_error(got, want);
        poot_test_util::check_close_unit_floor(got, want, tolerance).unwrap_or_else(|worst| {
            panic!("{label} step {step_idx}: device vs poot-eval oracle failed: {worst} (tol {tolerance:.3e})")
        });

        let f64_abs_err = poot_test_util::max_abs_error(got, &f64_want);
        let f64_rel_err = poot_test_util::max_unit_floor_error(got, &f64_want);
        poot_test_util::check_close_unit_floor(got, &f64_want, tolerance).unwrap_or_else(|worst| {
            panic!("{label} step {step_idx}: device vs independent f64 dequant oracle failed: {worst} (tol {tolerance:.3e})")
        });

        max_abs_err = max_abs_err.max(abs_err);
        max_rel_err = max_rel_err.max(rel_err);
        max_f64_abs_err = max_f64_abs_err.max(f64_abs_err);
        max_f64_rel_err = max_f64_rel_err.max(f64_rel_err);

        if step_idx == 0 {
            step0_oracle = want.to_vec();
        }
        step_outputs.push(got.to_vec());
        step_pairs.push(pairs);
    }

    exec.unload(exe).expect("unload Mixtral K-quant weights");

    assert_routing_invariants(label, expect_grouped, &step_pairs, &bundle.expected_pairs);

    // Repeat dispatch determinism: final step repeats step 0's exact input after intervening
    // dispatches with complementary expert selections, so its bits must match step 0 exactly.
    let first_bits: Vec<u32> = step_outputs[0].iter().map(|v| v.to_bits()).collect();
    let last_bits: Vec<u32> = step_outputs
        .last()
        .expect("at least two steps")
        .iter()
        .map(|v| v.to_bits())
        .collect();
    assert_eq!(
        first_bits, last_bits,
        "{label}: repeat dispatch of step 0 differed from initial dispatch (possible stale scratch)"
    );

    // Mutation check 1: wrong expert index (shift selected expert by +1 mod EXPERTS) must fail.
    let (wrong_expert_ref, _) =
        independent_f64_reference(&bundle.router_w, &decoded, &bundle.step_x[0], 1);
    let wrong_expert_err =
        poot_test_util::max_unit_floor_error(&step_outputs[0], &wrong_expert_ref);
    assert!(
        poot_test_util::check_close_unit_floor(&step_outputs[0], &wrong_expert_ref, tolerance)
            .is_err()
            && wrong_expert_err > MUTATION_MIN_ERROR,
        "{label}: wrong-expert mutation must fail oracle check (got err {wrong_expert_err:.3e})"
    );

    // Mutation check 2: doubling a selected expert's quant scale on the live device must fail.
    let active_expert = step_pairs[0][0].0;
    assert_quant_scale_mutation_fails_on_device(
        exec,
        target,
        bundle,
        policy,
        active_expert,
        &step0_oracle,
        tolerance,
    );

    MixtralKquantReport {
        max_abs_err,
        max_rel_err,
        max_f64_abs_err,
        max_f64_rel_err,
    }
}

/// Execute the Mixtral-shaped decode (`M = 1` token, `E = 8`, `top_k = 2`) packed `Q4_K` or `Q5_K`
/// MoE graph on `exec` across 5 repeat dispatches (covering all 8 experts and repeating step 0),
/// asserting indexed GEMV planning, tight parity against both `poot-eval` and the independent `f64`
/// dequant oracle, bit-identical repeat replay, and wrong-expert / wrong-scale mutation rejection.
pub fn assert_mixtral_kquant_decode_parity(
    exec: &mut dyn Executor,
    target: Target,
    format: WeightFormat,
) -> MixtralKquantReport {
    let bundle = decode_bundle(format);
    run_mixtral_kquant_parity(
        exec,
        target,
        format,
        &bundle,
        Policy::from(MatmulPrecision::Exact),
        false,
    )
}

/// Execute the Mixtral-shaped prefill/re-prefill (`M = 36` tokens / `72` routed rows, `E = 8`,
/// `top_k = 2`) packed `Q4_K` or `Q5_K` MoE graph on `exec` across 4 repeat dispatches with
/// complementary router selections (experts selected >32 times, sub-tile counts, and zero-token
/// experts), asserting `ExpertGroup` + tiled indexed contraction planning, tight parity against
/// both `poot-eval` and the independent `f64` dequant oracle, bit-identical repeat replay, and
/// wrong-expert / wrong-scale mutation rejection.
pub fn assert_mixtral_kquant_prefill_parity(
    exec: &mut dyn Executor,
    target: Target,
    format: WeightFormat,
) -> MixtralKquantReport {
    let bundle = prefill_bundle(format);
    run_mixtral_kquant_parity(
        exec,
        target,
        format,
        &bundle,
        Policy::indexed(IndexedRows::Grouped, MatmulPrecision::Exact),
        true,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Model-free soundness check for the Mixtral Q4_K/Q5_K fixtures: decoded weights span both
    /// signs at real-model magnitude, `poot-eval` agrees tightly with the independent `f64`
    /// `PackedPayload::decode_row` reference across all decode and prefill repeat steps, routing
    /// invariants hold, and both wrong-expert and doubled-quant-scale mutations fail the tolerance.
    #[test]
    fn mixtral_kquant_fixtures_match_independent_f64_reference_and_reject_mutations() {
        for format in [WeightFormat::Q4_K, WeightFormat::Q5_K] {
            for (is_prefill, bundle) in [
                (false, decode_bundle(format)),
                (true, prefill_bundle(format)),
            ] {
                let mut row = vec![0.0f32; HIDDEN];
                let (mut min_w, mut max_w) = (f32::INFINITY, f32::NEG_INFINITY);
                for r in 0..INTER {
                    bundle.gate_owners[0].decode_row(r, &mut row).unwrap();
                    for &w in &row {
                        assert!(w.is_finite(), "{format:?}: non-finite decoded weight");
                        min_w = min_w.min(w);
                        max_w = max_w.max(w);
                    }
                }
                assert!(
                    min_w < -WEIGHT_PEAK / 8.0 && max_w > WEIGHT_PEAK / 8.0,
                    "{format:?}: decoded weights should span both signs (min={min_w}, max={max_w})"
                );
                assert!(
                    min_w.abs().max(max_w.abs()) <= WEIGHT_PEAK * 1.1,
                    "{format:?}: decoded peak outside bound (min={min_w}, max={max_w})"
                );

                let decoded = DecodedExperts::from_bundle(&bundle);
                let mut eval_oracle = oracle_for(&bundle.fixture.graph, &bundle.fixture.store);
                let mut step_pairs = Vec::new();
                let mut step0_eval = Vec::new();
                for (step_idx, step) in bundle.fixture.steps.iter().enumerate() {
                    let want_eval = eval_oracle(step);
                    let eval_f32 = want_eval.as_f32().unwrap();
                    let (f64_ref, pairs) = independent_f64_reference(
                        &bundle.router_w,
                        &decoded,
                        &bundle.step_x[step_idx],
                        0,
                    );
                    poot_test_util::check_close_unit_floor(
                        eval_f32,
                        &f64_ref,
                        EXACT_ORACLE_TOLERANCE,
                    )
                    .unwrap_or_else(|e| {
                        panic!(
                            "{} step {step_idx}: poot-eval vs f64 reference diverged: {e}",
                            bundle.fixture.name
                        )
                    });
                    if step_idx == 0 {
                        step0_eval = eval_f32.to_vec();
                    }
                    step_pairs.push(pairs);
                }
                drop(eval_oracle);
                assert_routing_invariants(
                    bundle.fixture.name,
                    is_prefill,
                    &step_pairs,
                    &bundle.expected_pairs,
                );

                // Wrong expert index mutation fails tightly.
                let (wrong_expert, _) =
                    independent_f64_reference(&bundle.router_w, &decoded, &bundle.step_x[0], 1);
                let expert_err = poot_test_util::max_unit_floor_error(&step0_eval, &wrong_expert);
                assert!(
                    expert_err > MUTATION_MIN_ERROR,
                    "{}: wrong-expert mutation error too small ({expert_err:.3e})",
                    bundle.fixture.name
                );

                // Doubled quant scale mutation fails tightly.
                let active_expert = step_pairs[0][0].0;
                let mut mutated = bundle;
                mutated.gate_owners[active_expert] =
                    mutate_quant_scale(&mutated.gate_owners[active_expert]);
                let mutated_decoded = DecodedExperts::from_bundle(&mutated);
                let (wrong_scale, _) = independent_f64_reference(
                    &mutated.router_w,
                    &mutated_decoded,
                    &mutated.step_x[0],
                    0,
                );
                let scale_err = poot_test_util::max_unit_floor_error(&step0_eval, &wrong_scale);
                assert!(
                    scale_err > MUTATION_MIN_ERROR,
                    "{}: wrong-scale mutation error too small ({scale_err:.3e})",
                    mutated.fixture.name
                );
            }
        }
    }
}
