//! POOT-1175: what the Intel NPU lowering admits of a real small-Qwen graph.
//!
//! The graph is the shipped Qwen2 tracer's output at Qwen2.5-0.5B dimensions (hidden 896, 14 query heads over 2
//! key/value heads of 64, feed-forward 4864), one decoder layer, an 8-token prefill, synthetic weights. Every
//! equation is planned for the NPU on its own and the refusals are grouped by op and typed capability (the
//! first refusal alone would hide every other op class). The part the lowering admits runs on the device in
//! `poot-npu`'s `vpu_qwen` rows. The caps are SYNTHETIC (an NPU4 with a made-up compiler version): the table
//! depends on the target's arithmetic width, not on a measurement.

use poot_blocks::sampling::{Adjust, SampleSpec, sample_head};
use poot_graph_ir::op::SampleRule;
use poot_graph_plan::staged::StagedCompileError;
use poot_graph_plan::{Capability, CompileError, NpuTarget, PlanError, Target};
use poot_models::model::{KvDtype, KvLayout, StepShape, StepSpec};
use poot_models::registry::{RawConfig, Registry};
use poot_models::test_support::dense::{Dense, Family};
use poot_npu::vpu_refusals;
use poot_quant::StoredBytes;
use poot_quant::weights::{DenseWeight, WeightEntry, WeightStore};
use poot_target::{NarrowingContract, Queried, StepWidths, VendorCompilerId, VpuCaps, VpuTargetId};
use poot_tensor::DType;
use std::collections::BTreeMap;
use std::num::NonZeroUsize;

const HIDDEN: usize = 896;
const INTER: usize = 4864;
const HEADS: usize = 14;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 64;
const TOKENS: usize = 8;

fn caps() -> VpuCaps {
    VpuCaps {
        target: VpuTargetId::Npu4,
        compiler: Queried::Known(VendorCompilerId { major: 7, minor: 5 }),
        memory_budget_bytes: Queried::Unknown,
        narrowing: None,
        step_widths: StepWidths::new([TOKENS]).expect("8 is a power of two"),
    }
}

/// [`caps`] with the numerical contract F32 values are narrowed to FP16 under. SYNTHETIC like the rest: the
/// planner reads only that a contract exists; the recorded bound the device is held to is `poot-npu`'s.
fn narrowing_caps() -> VpuCaps {
    VpuCaps {
        narrowing: Some(NarrowingContract::new(10_000, 65_504)),
        ..caps()
    }
}

/// The Qwen2 tracer's prefill graph at Qwen2.5-0.5B dimensions, one layer, a vocabulary of 64.
fn traced_block() -> poot_graph_ir::Graph {
    let dense = Dense::new(Family::Qwen2)
        .vocab(64)
        .dims(HIDDEN, INTER, 1)
        .heads(HEADS, KV_HEADS)
        .head_dim(HEAD_DIM)
        .max_positions(64);
    let model = dense.f32_model();
    let shape = StepShape::new(
        NonZeroUsize::MIN,
        NonZeroUsize::new(TOKENS).unwrap(),
        NonZeroUsize::new(TOKENS).unwrap(),
    );
    model
        .model
        .trace(
            &StepSpec::step(shape),
            poot_graph_ir::TraceLimits::for_tests(),
        )
        .unwrap()
}

/// The traced block's refusals for the NPU, one line per (op, capability) with the equation count.
///
/// Without a recorded narrowing contract the F32 activations the tracer emits are refused as
/// `NarrowingContract { F32 }` on every arithmetic op the opset has; an op the opset lacks would be refused by
/// op whatever its dtype. So the table separates "the device computes in FP16 and the tracer emits F32" (one
/// cause, many ops) from the ops with no lowering at all.
fn refusal_table(
    graph: &poot_graph_ir::Graph,
    caps: &poot_target::VpuCaps,
) -> BTreeMap<String, usize> {
    let mut table = BTreeMap::new();
    for refusal in vpu_refusals(graph, caps).unwrap() {
        *table
            .entry(format!(
                "{:<28} {:?}",
                refusal.op.kind_name(),
                refusal.missing
            ))
            .or_default() += 1;
    }
    table
}

/// The traced block's refusals on a target that records no narrowing contract, pinned: (op, missing capability)
/// and the number of equations. Five groups of the 105 equations. Every op the block uses has an opset lowering
/// (POOT-1177), so what is left is one cause: the tracer emits F32 where the device computes FP16 and nothing
/// bounds narrowing it (POOT-1178), and the `cast` is a conversion through BF16 or an integer that changes the
/// value. The one `iota` is not planned (`compile` folds it into a constant), and the 44 equations the lowering
/// admits are the ones that move data, the two `dynamic_update_slice` among them.
const UNCONTRACTED_REFUSALS: [(&str, usize); 5] = [
    (
        "binary                       NarrowingContract { dtype: F32 }",
        36,
    ),
    ("cast                         DtypeLowering", 1),
    (
        "matmul                       NarrowingContract { dtype: F32 }",
        10,
    ),
    (
        "reduce                       NarrowingContract { dtype: F32 }",
        5,
    ),
    (
        "unary                        NarrowingContract { dtype: F32 }",
        8,
    ),
];

/// The same block on a target that records the contract: every refusal is gone. The F32 arithmetic is narrowed
/// at the region boundary, the additive attention-mask equation (`sub` by the literal `1e9`) saturates to
/// FP16's largest value (POOT-1180), the multiplicative one (`mul` by `1e9` of a factor comparisons alone fix
/// to -1, 0 or 1) saturates the same way because its product is exactly 0 or the sentinel (POOT-1278), and the
/// `cast` of the position into the mask's comparison is exact because the tracer declares the position below
/// the cache capacity (`IndexRange::below`), which FP16 holds exactly up to 2048.
const CONTRACTED_REFUSALS: [(&str, usize); 0] = [];

fn pinned(rows: &[(&str, usize)]) -> BTreeMap<String, usize> {
    rows.iter()
        .map(|&(line, count)| (line.to_string(), count))
        .collect()
}

/// Every equation of the Qwen2 tracer's block is planned for the NPU on its own and the refusals are listed
/// by op and typed capability, for a target without and with a narrowing contract. Then the block goes through
/// the production entry, which the planner refuses with a typed error naming the missing contract.
///
/// Mutation: in `compile` run `fuse_index_casts` for every target; the outcome is the untyped
/// `BinaryValueDtypeMismatch` edit error and the compile-outcome row fails.
///
/// Mutation: in `vpu_refusals` plan the narrowed graph without folding its ranges; the `iota` equation comes
/// back as an `UnfoldedIota` refusal and the table no longer matches.
///
/// Mutation: drop the `narrowed` clamp in `arithmetic_scalar` (poot-graph-plan); the `sub` by `1e9` comes
/// back as a `binary DtypeLowering` refusal and the contracted table no longer matches.
///
/// Mutation: make `computes` (poot-graph-plan) ignore `caps.narrowing`; the contracted table loses its F32
/// arithmetic admission or the uncontracted one its refusals, and a table no longer matches.
#[test]
fn the_traced_qwen2_block_is_refused_op_class_by_op_class() {
    let caps = caps();
    let graph = traced_block();
    let table = refusal_table(&graph, &caps);
    println!(
        "traced Qwen2.5-0.5B block, {} equations:",
        graph.eqns().len()
    );
    for (line, count) in &table {
        println!("{count:4}  {line}");
    }
    assert_eq!(table, pinned(&UNCONTRACTED_REFUSALS));
    let contracted = refusal_table(&graph, &narrowing_caps());
    println!("with the narrowing contract:");
    for (line, count) in &contracted {
        println!("{count:4}  {line}");
    }
    assert_eq!(contracted, pinned(&CONTRACTED_REFUSALS));
    // The pass pipeline leaves the graph valid for a non-GPU target (`fuse_index_casts` is GPU-only), so the block
    // reaches the planner and is refused with its first typed capability gap (POOT-1176).
    let outcome = compile_outcome(
        graph.clone(),
        Target::Npu(NpuTarget::Vpu {
            target: caps.target,
            caps,
        }),
    );
    println!("production compile of the traced block: {outcome}");
    assert!(
        outcome.contains("Refused")
            && outcome.contains("op: Binary(Mul)")
            && outcome.contains("missing: NarrowingContract { dtype: F32 }"),
        "the traced block compiles differently than pinned: {outcome}"
    );
    // With the contract the whole block compiles (the width check is a model step's, and this block is one).
    let contracted_outcome = compile_outcome(
        graph,
        Target::Npu(NpuTarget::Vpu {
            target: caps.target,
            caps: narrowing_caps(),
        }),
    );
    println!("production compile with the contract: {contracted_outcome}");
    assert_eq!(contracted_outcome, "compiled");
}

/// What `compile_staged` does with `graph` for `target`: the error it returns, in words.
fn compile_outcome(graph: poot_graph_ir::Graph, target: Target) -> String {
    use poot_graph_plan::{CompileLimits, CompileOptions};
    match poot_graph_plan::test_support::compile_single(
        &graph,
        target,
        &CompileOptions {
            npu: Some(poot_npu::npu_lowering()),
            ..CompileOptions::new(CompileLimits::STANDARD)
        },
    ) {
        Ok(_) => "compiled".to_string(),
        Err(error) => format!("{error:?}"),
    }
}

/// The chunk width of the wide step the NPU prepares, in tokens of one row.
const WIDE: usize = 128;
/// The cache capacity the wide step's KV states are declared with: two chunks of a prompt.
const CAPACITY: usize = 256;

/// Qwen2.5-0.5B's real dimensions: 24 layers, the vocabulary of 151936, untied head.
fn qwen2_5_0_5b() -> Dense {
    Dense::new(Family::Qwen2)
        .vocab(151_936)
        .dims(HIDDEN, INTER, 24)
        .heads(HEADS, KV_HEADS)
        .head_dim(HEAD_DIM)
        .max_positions(32_768)
}

/// The checkpoint's own weight formats, as the official `qwen2.5-0.5b-instruct-fp16.gguf` stores them: every matrix
/// F16 (the projections, the embedding and the head), every vector (norms, the Q/K/V biases) F32. F16 binds as
/// stored on the NPU (design npu-targets-1093 4.6): nothing is re-encoded. The values are zeros; the plan reads
/// only the graph's structure and the stored formats.
fn f16_gguf_store(dense: &Dense) -> WeightStore {
    let mut store = WeightStore::builder();
    for (key, shape) in dense.tensors() {
        let numel: usize = shape.iter().product();
        let (dtype, width) = if shape.len() == 1 {
            (DType::F32, 4)
        } else {
            (DType::F16, 2)
        };
        let weight =
            DenseWeight::try_new(dtype, shape, StoredBytes::from(vec![0u8; width * numel]))
                .unwrap();
        store.insert(key, WeightEntry::Dense(weight)).unwrap();
    }
    store.build()
}

/// Qwen2.5-0.5B's step graph of `tokens` tokens against [`CAPACITY`] cache positions, over the F16 checkpoint's
/// formats, with a contiguous F16 KV cache.
fn wide_step_graph(tokens: usize) -> poot_graph_ir::Graph {
    step_graph(tokens, KvLayout::Contiguous)
}

/// [`wide_step_graph`] over the KV layout `kv`.
fn step_graph(tokens: usize, kv: KvLayout) -> poot_graph_ir::Graph {
    let dense = qwen2_5_0_5b();
    let store = f16_gguf_store(&dense);
    let config = dense.config();
    let raw = RawConfig::HfJson {
        config: &config,
        generation: None,
        preprocessor: None,
    };
    let model = Registry::builtin()
        .unwrap()
        .build(&raw, &store)
        .unwrap()
        .model;
    let shape = StepShape::new(
        NonZeroUsize::MIN,
        NonZeroUsize::new(tokens).unwrap(),
        NonZeroUsize::new(CAPACITY).unwrap(),
    )
    .with_kv_dtype(KvDtype::F16)
    .with_kv(kv);
    model
        .trace(
            &StepSpec::step(shape),
            poot_graph_ir::TraceLimits::for_tests(),
        )
        .unwrap()
}

/// The wide step's target: the operator's narrowing contract and the widths it configured.
fn wide_target(widths: &[usize]) -> Target {
    let caps = VpuCaps {
        step_widths: StepWidths::new(widths.iter().copied()).unwrap(),
        ..narrowing_caps()
    };
    Target::Npu(NpuTarget::Vpu {
        target: caps.target,
        caps,
    })
}

/// POOT-1278 SC-001: the step graph of Qwen2.5-0.5B at its real dimensions (24 layers, vocabulary 151936, the
/// F16 checkpoint's own weight formats), 128 tokens of one row against a 256-position cache, plans on the Intel
/// NPU under the operator's `NarrowingContract` with no refusal: one graph region, whole-graph. Every equation of
/// the wide step is lowered, among them the two `DynamicUpdateSlice` per layer that write the KV cache at the
/// position the step carries as data.
///
/// Mutation: in `opset_op` (poot-npu `vpu_lowering`) delete the `OpKind::DynamicUpdateSlice` arm; the plan is
/// refused at the first KV write with `VpuOpset` and this row goes red.
///
/// Mutation: in `lower_eqn` drop the exactness check of the integer-to-float `Cast` (`exact` is always false); the
/// position cast of the causal mask is refused with `IntegerToFloat` and this row goes red.
///
/// Mutation: in `narrow_to_device_precision` make `mask_scale` always false; the mask's `mul` by `1e9` is refused
/// as `NarrowingRange` and this row goes red.
#[test]
fn the_qwen2_5_0_5b_wide_step_plans_on_the_npu_with_no_refusal() {
    let graph = wide_step_graph(WIDE);
    println!(
        "Qwen2.5-0.5B step of {WIDE} tokens: {} equations",
        graph.eqns().len()
    );
    let staged = compile_staged_for(graph, wide_target(&[WIDE])).expect("the wide step plans");
    let stages: Vec<_> = staged.stages().collect();
    assert_eq!(stages.len(), 1, "one program");
    let program = stages[0].2;
    assert_eq!(program.regions().len(), 1, "one whole-graph region");
    let updates = program
        .graph()
        .eqns()
        .iter()
        .filter(|eqn| matches!(eqn.op, poot_graph_ir::OpKind::DynamicUpdateSlice { .. }))
        .count();
    assert_eq!(
        updates,
        2 * 24,
        "every layer writes its K and V cache rows in the region"
    );
}

/// POOT-1278 SC-003 (the plan's half): the widths the operator configured are the only widths a model step plans
/// for. The same Qwen2.5-0.5B step of 128 tokens on a device configured for 64 and 256 is a typed
/// `StepWidth` refusal naming both, before one equation is lowered; a device configured for none refuses it too.
///
/// Mutation: in `compile_in_homes` (poot-graph-plan) skip the width check; the 64/256 target plans the 128-token
/// step and this row goes red.
#[test]
fn a_step_of_a_width_the_operator_did_not_configure_is_a_typed_refusal() {
    for widths in [&[64, 256][..], &[][..]] {
        let error = compile_staged_for(wide_step_graph(WIDE), wide_target(widths))
            .err()
            .unwrap_or_else(|| panic!("{widths:?}: the 128-token step planned"));
        let configured = StepWidths::new(widths.iter().copied()).unwrap();
        let StagedCompileError::Compile(compile) = &error else {
            panic!("{widths:?}: {error:?}")
        };
        let CompileError::Plan(plan) = compile else {
            panic!("{widths:?}: {error:?}")
        };
        assert!(
            matches!(
                &**plan,
                PlanError::StepWidth { width: WIDE, configured: got } if *got == configured
            ),
            "{widths:?}: {error:?}"
        );
    }
}

/// Qwen2.5-0.5B's wide step with the suffix of `spec` a driver appends, over a history pool of one row where
/// the suffix adjusts the logits.
fn wide_step_with_head(spec: SampleSpec) -> poot_graph_ir::Graph {
    with_head(wide_step_graph(WIDE), spec)
}

/// `step` with the suffix of `spec` appended to its logits.
fn with_head(step: poot_graph_ir::Graph, spec: SampleSpec) -> poot_graph_ir::Graph {
    use poot_graph_ir::builder::Resumed;
    let Resumed { builder, outputs } =
        poot_graph_ir::Builder::resume(step, poot_graph_ir::TraceLimits::for_tests()).unwrap();
    let pool = (spec.adjust != Adjust::None).then_some(NonZeroUsize::MIN);
    let head = sample_head(&builder, outputs.result, spec, pool).unwrap();
    let mut outputs = poot_graph_ir::Outputs {
        result: head.out,
        ..outputs
    };
    if let Some(history) = head.history {
        outputs = outputs.with_state(&[history]);
    }
    builder.finish(outputs).unwrap()
}

/// The typed refusal the planner raises for Qwen2.5-0.5B's wide step with the suffix of `spec`.
fn head_refusal(spec: SampleSpec) -> poot_graph_plan::Refusal {
    let error = compile_staged_for(wide_step_with_head(spec), wide_target(&[WIDE]))
        .err()
        .unwrap_or_else(|| panic!("{spec:?}: the head planned"));
    let StagedCompileError::Compile(CompileError::Plan(plan)) = &error else {
        panic!("{spec:?}: {error:?}")
    };
    let PlanError::Refused(refusal) = &**plan else {
        panic!("{spec:?}: {error:?}")
    };
    (**refusal).clone()
}

/// POOT-1710: Qwen2.5-0.5B's wide step with the greedy suffix plans on the Intel NPU as one graph region, the
/// pick included.
///
/// Mutation: delete the greedy `SampleToken` arm of `opset_op`; the pick is refused for want of an opset op.
#[test]
fn the_wide_step_with_the_greedy_head_plans_on_the_npu() {
    let greedy = wide_step_with_head(SampleSpec::draw(SampleRule::Greedy));
    let staged = compile_staged_for(greedy, wide_target(&[WIDE]))
        .expect("the wide step with its pick plans");
    let stages: Vec<_> = staged.stages().collect();
    assert_eq!(stages.len(), 1, "one program");
    let program = stages[0].2;
    assert_eq!(program.regions().len(), 1, "one whole-graph region");
    let picks = program
        .graph()
        .eqns()
        .iter()
        .filter(|eqn| matches!(eqn.op, poot_graph_ir::OpKind::SampleToken { .. }))
        .count();
    assert_eq!(picks, 1);
}

/// POOT-1711: the wide step as a server prepares it, over a paged KV pool, plans on the Intel NPU with the greedy
/// head as one graph region: the block addresses of every layer's two paged views are `I32` sums and products
/// the NPU computes.
///
/// Mutation: delete the word arm of `lower_eqn` (poot-npu `vpu_lowering`: `OpClass::Arithmetic` with an `I32`
/// output); the first block address is refused as `Binary(Mul)`, `DtypeLowering`.
#[test]
fn the_paged_wide_step_with_the_greedy_head_plans_on_the_npu() {
    let paged = KvLayout::Paged {
        pool_slots: NonZeroUsize::new(CAPACITY).unwrap(),
        seqs: NonZeroUsize::MIN,
    };
    let graph = with_head(
        step_graph(WIDE, paged),
        SampleSpec::draw(SampleRule::Greedy),
    );
    let staged = compile_staged_for(graph, wide_target(&[WIDE]))
        .expect("the paged wide step with its pick plans");
    let stages: Vec<_> = staged.stages().collect();
    assert_eq!(stages.len(), 1, "one program");
    let program = stages[0].2;
    assert_eq!(program.regions().len(), 1, "one whole-graph region");
    let graph = program.graph();
    let words: Vec<_> = graph
        .eqns()
        .iter()
        .filter(|eqn| graph.aval(eqn.out).dtype == DType::I32)
        .filter_map(|eqn| match eqn.op {
            poot_graph_ir::OpKind::Binary(op) => Some(op),
            _ => None,
        })
        .collect();
    // The compile shares one address computation among the views, which all read through one table.
    assert_eq!(
        words,
        [
            poot_graph_ir::ElementwiseBinOp::Mul,
            poot_graph_ir::ElementwiseBinOp::Add
        ],
        "the paged views' block address, a product and a sum in I32"
    );
}

/// A drawing head the Intel NPU does not lower is a typed refusal naming the first op without an opset op, not an
/// invalid graph.
///
/// Mutation: in `narrow_to_device_precision` leave the narrowed operands of an equation with no opset op as they
/// are (widen back for picks only); the graph is invalid and the refusal becomes a graph edit error.
#[test]
fn a_wide_step_with_a_drawing_head_is_a_typed_refusal_of_the_draw() {
    let refusal = head_refusal(SampleSpec::draw(SampleRule::Gumbel));
    assert!(
        matches!(refusal.op, poot_graph_ir::OpKind::RandomUniform { .. })
            && refusal.missing == Capability::VpuOpset,
        "{refusal:?}"
    );
}

/// A greedy head that does more than pick is a typed refusal too. The penalties and the logit bias, and guided
/// decoding on top of them, stop first at the repetition penalty, which divides the logits by a value the request
/// supplies, so nothing bounds the divisor (POOT-1704). The head also counts the token it picked, and that `I32`
/// converted back to a float has no range declared inside FP16's exact integers, which the equation-by-equation
/// listing shows behind the divide. Logprobs stop at the `log` the opset table has no arm for.
///
/// Mutation: in `lower_eqn` do not call `admit_divisor`; the first refusal of the adjusted and guided heads is no
/// longer the divide. Mutation: in `lower_eqn` take every integer-to-float `Cast` as exact; the listing holds no
/// cast refusal. Mutation: in `opset_op` give `log` the `exp` arm; the logprobs head is not refused at `log`.
#[test]
fn a_wide_step_with_penalties_bias_guidance_or_logprobs_is_a_typed_refusal() {
    let greedy = SampleSpec::draw(SampleRule::Greedy);
    for spec in [greedy.adjusted(), greedy.guided()] {
        let refusal = head_refusal(spec);
        assert!(
            matches!(
                refusal.op,
                poot_graph_ir::OpKind::Binary(poot_graph_ir::ElementwiseBinOp::Div)
            ) && matches!(refusal.missing, Capability::DivisorRange { .. }),
            "{spec:?}: {refusal:?}"
        );
        let caps = VpuCaps {
            step_widths: StepWidths::new([WIDE]).unwrap(),
            ..narrowing_caps()
        };
        let refusals = vpu_refusals(&wide_step_with_head(spec), &caps).unwrap();
        assert!(
            refusals.iter().any(|refusal| {
                matches!(refusal.op, poot_graph_ir::OpKind::Cast { to: DType::F16 })
                    && refusal.missing
                        == Capability::IntegerToFloat {
                            to: DType::F16,
                            exact_limit: 2048,
                        }
            }),
            "{spec:?}: {refusals:?}"
        );
    }
    let logprobs = greedy.with_logprobs(2);
    let refusal = head_refusal(logprobs);
    assert!(
        matches!(
            refusal.op,
            poot_graph_ir::OpKind::Unary(poot_graph_ir::ElementwiseUnOp::Log)
        ) && refusal.missing == Capability::VpuOpset,
        "{refusal:?}"
    );
}

/// `graph` compiled for `target` through the production entry, over one device.
fn compile_staged_for(
    graph: poot_graph_ir::Graph,
    target: Target,
) -> Result<poot_graph_plan::staged::StagedProgram, StagedCompileError> {
    use poot_graph_plan::{CompileLimits, CompileOptions};
    poot_graph_plan::test_support::compile_single(
        &graph,
        target,
        &CompileOptions {
            npu: Some(poot_npu::npu_lowering()),
            ..CompileOptions::new(CompileLimits::STANDARD)
        },
    )
}
