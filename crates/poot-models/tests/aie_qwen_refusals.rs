//! POOT-1723: what the AMD AIE target refuses of a real small-Qwen step.
//!
//! The graph is the shipped Qwen2 tracer's output at Qwen2.5-0.5B dimensions (hidden 896, 14 query heads over 2
//! key/value heads of 64, feed-forward 4864, vocabulary 151936), one decoder layer, a step of 64 tokens against a
//! cache of 256 positions over BF16 weights, with the greedy pick the driver appends. [`every_refusal`] runs the
//! compile passes and asks the planner about every equation of the graph they produce, and the packaging about
//! every equation that plans: `compile` stops at the first refusal, which hides every other op class. The two lists
//! are pinned, so a capability a card adds removes exactly its lines. The listing skips compile's whole-program
//! checks ([`every_refusal`]), so two empty lists would not prove the step compiles. The caps are SYNTHETIC: XDNA2's limits as the
//! device rows measure them (`poot-npu`'s `device.rs`), with no device behind them.

use poot_blocks::sampling::{SampleSpec, sample_head};
use poot_graph_ir::builder::Resumed;
use poot_graph_ir::op::SampleRule;
use poot_graph_ir::{Atom, Graph, OpKind};
use poot_graph_plan::test_support::{EveryRefusal, every_refusal};
use poot_graph_plan::{
    Capability, CompileError, CompileLimits, CompileOptions, NpuTarget, PlanError, Refusal, Target,
    compile,
};
use poot_kernelgen::KernelGenError;
use poot_models::model::{KvDtype, StepShape, StepSpec};
use poot_models::test_support::dense::{Dense, Family};
use poot_target::aie::RegionLimits;
use poot_target::{AieCaps, AieTargetId, Queried, StepWidths};
use poot_tensor::DType;
use std::collections::BTreeMap;
use std::num::NonZeroUsize;

/// The tokens of one step.
const TOKENS: usize = 64;
/// The cache capacity the step's KV states are declared with.
const CAPACITY: usize = 256;

/// XDNA2's limits, restated: SYNTHETIC in that no device reports them here.
fn caps() -> AieCaps {
    AieCaps {
        target: AieTargetId::Xdna2,
        tile_local_bytes: Queried::Known(64 * 1024 - 1024),
        host_bindings: Queried::Known(5),
        instruction_bytes: Queried::Known(1 << 20),
        memory_budget_bytes: Queried::Known(1 << 36),
        region: RegionLimits {
            compute_tiles: Queried::Known(32),
            tile_input_channels: Queried::Known(2),
            tile_output_channels: Queried::Known(2),
            host_input_streams: Queried::Known(16),
            host_output_streams: Queried::Known(16),
            shim_transfer_loops: Queried::Known(4),
            shim_four_loop_repeats: Queried::Known(64),
            shim_loop_elements: Queried::Known(1023),
            shim_stride_elements: Queried::Known(1 << 20),
            core_work_per_run: Queried::Known(12_000_000),
        },
        step_widths: StepWidths::new([TOKENS]).expect("64 is a power of two"),
        matrix_units: AieTargetId::Xdna2.matrix_units(),
    }
}

/// Qwen2.5-0.5B's step graph over BF16 weights with `layers` decoder layers, the greedy pick appended.
fn step_graph_layers(layers: usize, kv: KvDtype) -> Graph {
    let dense = Dense::new(Family::Qwen2)
        .vocab(151_936)
        .dims(896, 4864, layers)
        .heads(14, 2)
        .head_dim(64)
        .max_positions(32_768);
    let shape = StepShape::new(
        NonZeroUsize::MIN,
        NonZeroUsize::new(TOKENS).unwrap(),
        NonZeroUsize::new(CAPACITY).unwrap(),
    )
    .with_kv_dtype(kv);
    let traced = dense
        .zeroed_model(DType::BF16)
        .model
        .trace(
            &StepSpec::step(shape),
            poot_graph_ir::TraceLimits::for_tests(),
        )
        .unwrap();
    let Resumed { builder, outputs } =
        poot_graph_ir::Builder::resume(traced, poot_graph_ir::TraceLimits::for_tests()).unwrap();
    let head = sample_head(
        &builder,
        outputs.result,
        SampleSpec::draw(SampleRule::Greedy),
        None,
    )
    .unwrap();
    let outputs = poot_graph_ir::Outputs {
        result: head.out,
        ..outputs
    };
    builder.finish(outputs).unwrap()
}

/// Qwen2.5-0.5B's step graph over BF16 weights with one layer, the greedy pick appended.
fn step_graph(kv: KvDtype) -> Graph {
    step_graph_layers(1, kv)
}

fn refusals_for(layers: usize, kv: KvDtype) -> EveryRefusal {
    every_refusal(
        &step_graph_layers(layers, kv),
        &Target::Npu(NpuTarget::Aie {
            target: AieTargetId::Xdna2,
            caps: caps(),
        }),
        &CompileOptions {
            npu: Some(poot_npu::npu_lowering()),
            ..CompileOptions::new(CompileLimits::STANDARD)
        },
    )
    .expect("every equation is planned or refused")
}

fn refusals(kv: KvDtype) -> EveryRefusal {
    refusals_for(1, kv)
}

/// One refused equation as a line: its op, its operands (a literal by value) and result, and what is missing.
fn line(graph: &Graph, refusal: &Refusal) -> String {
    let eqn = graph
        .eqns()
        .iter()
        .find(|eqn| eqn.out == refusal.eqn)
        .expect("a refusal names an equation of the graph");
    let op = match &eqn.op {
        OpKind::Binary(op) => format!("binary {op:?}"),
        OpKind::Unary(op) => format!("unary {op:?}"),
        OpKind::Cast { to } => format!("cast {to:?}"),
        other => other.kind_name().to_string(),
    };
    let tensor = |value| {
        let aval = graph.aval(value);
        format!("{:?}{:?}", aval.dtype, aval.shape)
    };
    let inputs: Vec<String> = eqn
        .inputs
        .iter()
        .map(|atom| match atom {
            Atom::Value(value) => tensor(*value),
            Atom::Lit(scalar) => format!("{scalar:?}"),
        })
        .collect();
    let missing = match &refusal.missing {
        Capability::KernelGen(KernelGenError::Unsupported { reason, .. }) => reason.to_string(),
        Capability::AieLimit(limit) => limit.to_string(),
        other => format!("{other:?}"),
    };
    format!(
        "{op} {} -> {}: {missing}",
        inputs.join(" "),
        tensor(eqn.out)
    )
}

/// The refusals as lines with their equation counts.
fn table(graph: &Graph, refused: &[Refusal]) -> BTreeMap<String, usize> {
    let mut table = BTreeMap::new();
    for refusal in refused {
        *table.entry(line(graph, refusal)).or_default() += 1;
    }
    table
}

fn pinned(parts: &[&[(usize, &str)]]) -> BTreeMap<String, usize> {
    let mut table = BTreeMap::new();
    for &(count, line) in parts.iter().copied().flatten() {
        assert!(
            table.insert(line.to_string(), count).is_none(),
            "{line} is pinned twice"
        );
    }
    table
}

fn print(title: &str, table: &BTreeMap<String, usize>) {
    println!("== {title}: {} equations", table.values().sum::<usize>());
    for (line, count) in table {
        println!("    ({count}, \"{line}\"),");
    }
}

/// The planner refusals both cache dtypes share.
/// POOT-1724: every movement op (reshape, broadcast, transpose, slice, concat), embedding gather and
/// runtime-index KV state update plans on AIE.
/// POOT-1725: every matmul and folded transposed BF16 dense contraction of the step (leading batch, M=1 vocab
/// head, large FFN budgets, and two runtime F32 attention operands) plans and packages on AIE.
/// POOT-1726: greedy `SampleToken` (`F32[1, 1, 151936] -> I32[1, 1, 2]`) plans and packages on AIE; zero
/// refusals remain across the entire traced Qwen2.5-0.5B step graph.
const PLANNING_SHARED: &[(usize, &str)] = &[];
/// The planner refusals only the F32 cache has.
const PLANNING_F32_KV: &[(usize, &str)] = &[];
/// The planner refusals only the BF16 cache has.
const PLANNING_BF16_KV: &[(usize, &str)] = &[];

/// The equations that plan and fit no region of their own, which both cache dtypes share.
/// POOT-1730: every elementwise (unary, binary, broadcast, literal), cast, reduce, fused norm and gather
/// equation of the step is cut into runs/tiles when it exceeds tile memory, so none remains here.
const PACKAGING_SHARED: &[(usize, &str)] = &[];
/// As [`PACKAGING_SHARED`], only with the F32 cache.
const PACKAGING_F32_KV: &[(usize, &str)] = &[];
/// As [`PACKAGING_SHARED`], only with the BF16 cache.
const PACKAGING_BF16_KV: &[(usize, &str)] = &[];

/// Every refusal of the step on XDNA2, pinned by op, shapes and what is missing: what the planner refuses of each
/// equation, and which of the equations it plans fit no region.
///
/// Mutation: in `plan_aie_eqn` give `cast_ops!` back to the `GpuOnly` arm; the casts come back as planner
/// refusals. Mutation: in `movement::plan_serialized` refuse `OpKind::DynamicUpdateSlice` or `OpKind::Transpose`;
/// those movement equations come back as planner refusals. Mutation: in `choose_run_tiling` return `Ok(None)`;
/// oversized equations and 3-input updates come back as packaging refusals.
#[test]
fn the_traced_qwen2_step_is_refused_on_xdna2_line_by_line() {
    let cases = [
        (KvDtype::F32, 86, PLANNING_F32_KV, PACKAGING_F32_KV),
        (KvDtype::Bf16, 88, PLANNING_BF16_KV, PACKAGING_BF16_KV),
    ];
    let mut mismatches = Vec::new();
    for (kv, equations, planning, packaging) in cases {
        let refused = refusals(kv);
        let got_planning = table(&refused.graph, &refused.planning);
        let got_packaging = table(&refused.graph, &refused.packaging);
        println!("KV {kv:?}: {} equations", refused.graph.eqns().len());
        print("planning", &got_planning);
        print("packaging", &got_packaging);
        if refused.graph.eqns().len() != equations {
            mismatches.push(format!(
                "KV {kv:?}: {} equations",
                refused.graph.eqns().len()
            ));
        }
        if got_planning != pinned(&[PLANNING_SHARED, planning]) {
            mismatches.push(format!("KV {kv:?}: the planner's refusals differ"));
        }
        if got_packaging != pinned(&[PACKAGING_SHARED, packaging]) {
            mismatches.push(format!("KV {kv:?}: the packaging refusals differ"));
        }
    }
    assert!(mismatches.is_empty(), "{}", mismatches.join("\n"));
}

/// POOT-1726: with zero planning and packaging refusals remaining, the whole traced Qwen2.5-0.5B one-layer
/// step graph (both F32 and BF16 KV caches, with the greedy sampling head appended) compiles end-to-end
/// through [`compile`] on `Target::Aie`.
#[test]
fn the_traced_qwen2_step_compiles_for_xdna2() {
    let target = Target::Npu(NpuTarget::Aie {
        target: AieTargetId::Xdna2,
        caps: caps(),
    });
    let options = CompileOptions {
        npu: Some(poot_npu::npu_lowering()),
        ..CompileOptions::new(CompileLimits::STANDARD)
    };
    for kv in [KvDtype::F32, KvDtype::Bf16] {
        let program = compile(&step_graph(kv), &target, &options).unwrap_or_else(|e| {
            panic!("KV {kv:?}: whole step graph failed to compile for XDNA2: {e}")
        });
        assert!(
            !program.regions().is_empty(),
            "KV {kv:?}: compiled program has regions"
        );
    }
}

/// POOT-1727: Qwen2.5-0.5B at its real 24 layers (BF16 weights, 64-token step against a 256-position cache,
/// greedy pick appended, both F32 and BF16 KV caches) has zero planning refusals, zero packaging refusals,
/// and compiles end-to-end through [`compile`] on `Target::Aie` (covering the whole-program checks that
/// [`every_refusal`] skips).
///
/// Mutation: in `plan_aie_eqn` refuse `OpKind::SampleToken` or `OpKind::DynamicUpdateSlice`, or in
/// `compile_in_homes` skip `StepWidths` admission; the refusal table or the step-width refusal row goes red.
#[test]
fn the_real_24_layer_qwen2_step_has_zero_refusals_and_compiles_for_xdna2() {
    let target = Target::Npu(NpuTarget::Aie {
        target: AieTargetId::Xdna2,
        caps: caps(),
    });
    let options = CompileOptions {
        npu: Some(poot_npu::npu_lowering()),
        ..CompileOptions::new(CompileLimits::STANDARD)
    };
    let cases = [
        (KvDtype::F32, 1627, PLANNING_F32_KV, PACKAGING_F32_KV),
        (KvDtype::Bf16, 1675, PLANNING_BF16_KV, PACKAGING_BF16_KV),
    ];
    for (kv, expected_eqns, planning, packaging) in cases {
        let refused = refusals_for(24, kv);
        let got_planning = table(&refused.graph, &refused.planning);
        let got_packaging = table(&refused.graph, &refused.packaging);
        println!(
            "24-layer KV {kv:?}: {} equations",
            refused.graph.eqns().len()
        );
        print("24-layer planning", &got_planning);
        print("24-layer packaging", &got_packaging);
        assert_eq!(
            refused.graph.eqns().len(),
            expected_eqns,
            "24-layer KV {kv:?}: equation count changed"
        );
        assert_eq!(
            got_planning,
            pinned(&[PLANNING_SHARED, planning]),
            "24-layer KV {kv:?}: planner refusals differ"
        );
        assert_eq!(
            got_packaging,
            pinned(&[PACKAGING_SHARED, packaging]),
            "24-layer KV {kv:?}: packaging refusals differ"
        );

        let program = compile(&step_graph_layers(24, kv), &target, &options).unwrap_or_else(|e| {
            panic!("24-layer KV {kv:?}: whole step graph failed to compile for XDNA2: {e}")
        });
        let regions = program.regions();
        assert!(
            !regions.is_empty(),
            "24-layer KV {kv:?}: compiled program has regions"
        );
        let updates = program
            .graph()
            .eqns()
            .iter()
            .filter(|eqn| matches!(eqn.op, OpKind::DynamicUpdateSlice { .. }))
            .count();
        assert_eq!(
            updates,
            2 * 24,
            "24-layer KV {kv:?}: every layer writes its K and V cache rows"
        );

        // Count distinct hardware contexts (`AieRegionLoader::compile` keys each region by `recipe.canonical()`
        // plus each tile's `body` and optional `carried` body; `KernelTable::region_kernel` deduplicates by that
        // identity and calls `XdnaDevice::load_kernel` once per unique identity).
        let mut distinct = BTreeMap::<(String, Vec<String>), usize>::new();
        for (ri, region) in regions.iter().enumerate() {
            let (recipe, programs) = poot_npu::region_link(&program, region).unwrap_or_else(|e| {
                panic!("24-layer KV {kv:?}: region {ri} link recipe failed: {e}")
            });
            let bodies: Vec<String> = programs
                .iter()
                .flat_map(|p| std::iter::once(p.body).chain(p.carried))
                .map(|b| format!("{b:?}"))
                .collect();
            *distinct.entry((recipe.canonical(), bodies)).or_default() += 1;
        }
        println!(
            "24-layer KV {kv:?}: total regions = {}, distinct hardware contexts = {}",
            regions.len(),
            distinct.len(),
        );
        assert!(!distinct.is_empty());
    }
}

/// POOT-1727: an XDNA2 target configured for a set of step widths compiles a model step only at those widths;
/// any other width (and `StepWidths::NONE`) is refused with `PlanError::StepWidth` before lowering any equation.
///
/// Mutation: in `compile_in_homes` (poot-graph-plan) skip the `target.step_widths()` check; the 128/256 and
/// empty targets compile the 64-token step and this row goes red.
#[test]
fn an_xdna2_step_of_an_unconfigured_width_is_a_typed_refusal() {
    let options = CompileOptions {
        npu: Some(poot_npu::npu_lowering()),
        ..CompileOptions::new(CompileLimits::STANDARD)
    };
    let graph = step_graph_layers(24, KvDtype::Bf16);
    for widths in [&[128, 256][..], &[][..]] {
        let configured = StepWidths::new(widths.iter().copied()).unwrap();
        let target = Target::Npu(NpuTarget::Aie {
            target: AieTargetId::Xdna2,
            caps: AieCaps {
                step_widths: configured,
                ..caps()
            },
        });
        let error = compile(&graph, &target, &options)
            .err()
            .unwrap_or_else(|| panic!("{widths:?}: the 64-token step compiled"));
        assert!(
            matches!(
                error,
                CompileError::Plan(ref plan)
                    if matches!(**plan, PlanError::StepWidth { width: TOKENS, configured: got } if got == configured)
            ),
            "{widths:?}: expected PlanError::StepWidth {{ width: {TOKENS}, configured: {configured:?} }}, got {error:?}"
        );
    }
}
