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
use poot_graph_plan::{Capability, CompileLimits, CompileOptions, NpuTarget, Refusal, Target};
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

/// Qwen2.5-0.5B's step graph over BF16 weights with one layer, the greedy pick appended.
fn step_graph(kv: KvDtype) -> Graph {
    let dense = Dense::new(Family::Qwen2)
        .vocab(151_936)
        .dims(896, 4864, 1)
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

fn refusals(kv: KvDtype) -> EveryRefusal {
    every_refusal(
        &step_graph(kv),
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
const PLANNING_SHARED: &[(usize, &str)] = &[
    (
        2,
        "broadcast F32[1, 2, 1, 256, 64] -> F32[1, 2, 7, 256, 64]: GpuOnly",
    ),
    (2, "broadcast F32[128] -> F32[1, 64, 128]: GpuOnly"),
    (1, "broadcast F32[896] -> F32[1, 64, 896]: GpuOnly"),
    (
        1,
        "concat F32[1, 14, 64, 32] F32[1, 14, 64, 32] -> F32[1, 14, 64, 64]: GpuOnly",
    ),
    (
        1,
        "concat F32[1, 2, 64, 32] F32[1, 2, 64, 32] -> F32[1, 2, 64, 64]: GpuOnly",
    ),
    (
        1,
        "gather BF16[151936, 896] I32[1, 64] -> BF16[1, 64, 896]: only a gather of F32 or I32 elements has an AIE schedule",
    ),
    (
        1,
        "matmul F32[1, 1, 896] BF16[896, 151936] -> F32[1, 1, 151936]: AieSchedule",
    ),
    (
        1,
        "matmul F32[1, 14, 64, 256] F32[1, 14, 256, 64] -> F32[1, 14, 64, 64]: AieSchedule",
    ),
    (
        1,
        "matmul F32[1, 14, 64, 64] F32[1, 14, 64, 256] -> F32[1, 14, 64, 256]: AieSchedule",
    ),
    (
        1,
        "matmul F32[1, 64, 4864] BF16[4864, 896] -> F32[1, 64, 896]: AieSchedule",
    ),
    (
        2,
        "matmul F32[1, 64, 896] BF16[896, 128] -> F32[1, 64, 128]: AieSchedule",
    ),
    (
        2,
        "matmul F32[1, 64, 896] BF16[896, 4864] -> F32[1, 64, 4864]: AieSchedule",
    ),
    (
        2,
        "matmul F32[1, 64, 896] BF16[896, 896] -> F32[1, 64, 896]: AieSchedule",
    ),
    (
        2,
        "reshape F32[1, 2, 256, 64] -> F32[1, 2, 1, 256, 64]: GpuOnly",
    ),
    (
        2,
        "reshape F32[1, 2, 7, 256, 64] -> F32[1, 14, 256, 64]: GpuOnly",
    ),
    (2, "reshape F32[1, 64, 128] -> F32[1, 64, 2, 64]: GpuOnly"),
    (1, "reshape F32[1, 64, 14, 64] -> F32[1, 64, 896]: GpuOnly"),
    (2, "reshape F32[1, 64, 64] -> F32[1, 1, 64, 64]: GpuOnly"),
    (1, "reshape F32[1, 64, 896] -> F32[1, 64, 14, 64]: GpuOnly"),
    (1, "reshape F32[1, 64] -> F32[1, 1, 64, 1]: GpuOnly"),
    (1, "reshape F32[256] -> F32[1, 1, 1, 256]: GpuOnly"),
    (1, "reshape I32[1, 1] -> I32[]: GpuOnly"),
    (1, "sample_token F32[1, 1, 151936] -> I32[1, 1, 2]: GpuOnly"),
    (2, "slice F32[1, 14, 64, 64] -> F32[1, 14, 64, 32]: GpuOnly"),
    (2, "slice F32[1, 2, 64, 64] -> F32[1, 2, 64, 32]: GpuOnly"),
    (1, "slice F32[1, 64, 896] -> F32[1, 1, 896]: GpuOnly"),
    (1, "slice I32[1, 64] -> I32[1, 1]: GpuOnly"),
    (2, "transpose BF16[128, 896] -> BF16[896, 128]: GpuOnly"),
    (
        1,
        "transpose BF16[151936, 896] -> BF16[896, 151936]: GpuOnly",
    ),
    (2, "transpose BF16[4864, 896] -> BF16[896, 4864]: GpuOnly"),
    (1, "transpose BF16[896, 4864] -> BF16[4864, 896]: GpuOnly"),
    (2, "transpose BF16[896, 896] -> BF16[896, 896]: GpuOnly"),
    (
        1,
        "transpose F32[1, 14, 256, 64] -> F32[1, 14, 64, 256]: GpuOnly",
    ),
    (
        1,
        "transpose F32[1, 14, 64, 64] -> F32[1, 64, 14, 64]: GpuOnly",
    ),
    (
        1,
        "transpose F32[1, 64, 14, 64] -> F32[1, 14, 64, 64]: GpuOnly",
    ),
    (
        2,
        "transpose F32[1, 64, 2, 64] -> F32[1, 2, 64, 64]: GpuOnly",
    ),
];
/// The planner refusals only the F32 cache has.
const PLANNING_F32_KV: &[(usize, &str)] = &[(
    2,
    "dynamic_update_slice F32[1, 2, 256, 64] F32[1, 2, 64, 64] I32[] -> F32[1, 2, 256, 64]: GpuOnly",
)];
/// The planner refusals only the BF16 cache has.
const PLANNING_BF16_KV: &[(usize, &str)] = &[(
    2,
    "dynamic_update_slice BF16[1, 2, 256, 64] F32[1, 2, 64, 64] I32[] -> BF16[1, 2, 256, 64]: GpuOnly",
)];

/// The equations that plan and fit no region of their own, which both cache dtypes share.
const PACKAGING_SHARED: &[(usize, &str)] = &[
    (
        1,
        "binary Add F32[1, 14, 64, 256] F32[1, 1, 64, 256] -> F32[1, 14, 64, 256]: link recipe tile-local bytes: needed 3801088, the target offers 64512",
    ),
    (
        1,
        "binary Add F32[1, 14, 64, 64] F32[1, 14, 64, 64] -> F32[1, 14, 64, 64]: link recipe tile-local bytes: needed 1376256, the target offers 64512",
    ),
    (
        1,
        "binary Add F32[1, 2, 64, 64] F32[1, 2, 64, 64] -> F32[1, 2, 64, 64]: link recipe tile-local bytes: needed 196608, the target offers 64512",
    ),
    (
        2,
        "binary Add F32[1, 64, 128] F32[1, 64, 128] -> F32[1, 64, 128]: link recipe tile-local bytes: needed 196608, the target offers 64512",
    ),
    (
        1,
        "binary Add F32[1, 64, 4864] F32(1.0) -> F32[1, 64, 4864]: link recipe tile-local bytes: needed 4980736, the target offers 64512",
    ),
    (
        3,
        "binary Add F32[1, 64, 896] F32[1, 64, 896] -> F32[1, 64, 896]: link recipe tile-local bytes: needed 1376256, the target offers 64512",
    ),
    (
        1,
        "binary Div F32[1, 14, 64, 256] F32[1, 14, 64, 1] -> F32[1, 14, 64, 256]: link recipe tile-local bytes: needed 3677184, the target offers 64512",
    ),
    (
        1,
        "binary Div F32[1, 64, 4864] F32[1, 64, 4864] -> F32[1, 64, 4864]: link recipe tile-local bytes: needed 7471104, the target offers 64512",
    ),
    (
        1,
        "binary Ge F32[1, 1, 64, 1] F32[1, 1, 1, 256] -> F32[1, 1, 64, 256]: link recipe tile-local bytes: needed 133632, the target offers 64512",
    ),
    (
        1,
        "binary Mul F32[1, 1, 64, 256] F32(1000000000.0) -> F32[1, 1, 64, 256]: link recipe tile-local bytes: needed 262144, the target offers 64512",
    ),
    (
        1,
        "binary Mul F32[1, 14, 64, 256] F32(0.125) -> F32[1, 14, 64, 256]: link recipe tile-local bytes: needed 3670016, the target offers 64512",
    ),
    (
        2,
        "binary Mul F32[1, 14, 64, 64] F32[1, 1, 64, 64] -> F32[1, 14, 64, 64]: link recipe tile-local bytes: needed 950272, the target offers 64512",
    ),
    (
        2,
        "binary Mul F32[1, 2, 64, 64] F32[1, 1, 64, 64] -> F32[1, 2, 64, 64]: link recipe tile-local bytes: needed 163840, the target offers 64512",
    ),
    (
        1,
        "binary Mul F32[1, 64, 4864] F32[1, 64, 4864] -> F32[1, 64, 4864]: link recipe tile-local bytes: needed 7471104, the target offers 64512",
    ),
    (
        1,
        "binary Sub F32[1, 1, 64, 256] F32(1.0) -> F32[1, 1, 64, 256]: link recipe tile-local bytes: needed 262144, the target offers 64512",
    ),
    (
        1,
        "binary Sub F32[1, 14, 64, 256] F32[1, 14, 64, 1] -> F32[1, 14, 64, 256]: link recipe tile-local bytes: needed 3677184, the target offers 64512",
    ),
    (
        1,
        "cast F32 BF16[1, 64, 896] -> F32[1, 64, 896]: link recipe tile-local bytes: needed 688128, the target offers 64512",
    ),
    (
        2,
        "fused_row F32[1, 64, 896] F32[896] -> F32[1, 64, 896]: link recipe tile-local bytes: needed 924672, the target offers 64512",
    ),
    (
        2,
        "gather F32[256, 64] I32[1, 64] -> F32[1, 64, 64]: link recipe tile-local bytes: needed 164352, the target offers 64512",
    ),
    (
        2,
        "reduce F32[1, 14, 64, 256] -> F32[1, 14, 64, 1]: link recipe tile-local bytes: needed 1842176, the target offers 64512",
    ),
    (
        1,
        "unary Exp F32[1, 14, 64, 256] -> F32[1, 14, 64, 256]: link recipe tile-local bytes: needed 3670016, the target offers 64512",
    ),
    (
        1,
        "unary Exp F32[1, 64, 4864] -> F32[1, 64, 4864]: link recipe tile-local bytes: needed 4980736, the target offers 64512",
    ),
    (
        1,
        "unary Neg F32[1, 14, 64, 32] -> F32[1, 14, 64, 32]: link recipe tile-local bytes: needed 458752, the target offers 64512",
    ),
    (
        1,
        "unary Neg F32[1, 2, 64, 32] -> F32[1, 2, 64, 32]: link recipe tile-local bytes: needed 65536, the target offers 64512",
    ),
    (
        1,
        "unary Neg F32[1, 64, 4864] -> F32[1, 64, 4864]: link recipe tile-local bytes: needed 4980736, the target offers 64512",
    ),
];
/// As [`PACKAGING_SHARED`], only with the F32 cache.
const PACKAGING_F32_KV: &[(usize, &str)] = &[];
/// As [`PACKAGING_SHARED`], only with the BF16 cache.
const PACKAGING_BF16_KV: &[(usize, &str)] = &[(
    2,
    "cast F32 BF16[1, 2, 256, 64] -> F32[1, 2, 256, 64]: link recipe tile-local bytes: needed 393216, the target offers 64512",
)];

/// Every refusal of the step on XDNA2, pinned by op, shapes and what is missing: what the planner refuses of each
/// equation, and which of the equations it plans fit no region.
///
/// Mutation: in `plan_aie_eqn` give `cast_ops!` back to the `GpuOnly` arm; the casts come back as planner
/// refusals. Mutation: in `serialized_pointwise` refuse a literal operand, or an operand whose shape is not the
/// output's; the binaries of that kind come back as planner refusals. Mutation: in `every_refusal` drop the
/// refusals the packaging walk reports; the packaging list is empty and no longer matches.
#[test]
fn the_traced_qwen2_step_is_refused_on_xdna2_line_by_line() {
    let cases = [
        (KvDtype::F32, 94, PLANNING_F32_KV, PACKAGING_F32_KV),
        (KvDtype::Bf16, 96, PLANNING_BF16_KV, PACKAGING_BF16_KV),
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
