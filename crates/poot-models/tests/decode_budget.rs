//! POOT-1254: what one decoder layer of a decode step costs, per reference target, held to a budget.
//!
//! The graph is the shipped Qwen3 tracer at Qwen3-0.6B's dimensions over a BF16 checkpoint: one token at
//! position 15 of a 4096-position cache, compiled for each reference target through the production compile
//! with default options. A layer's cost is the difference between the programs of three and of two layers,
//! so everything outside the layers (the embedding, the final norm, the head, sampling) cancels.
//!
//! - **Dispatches** are the kernel launches of the layer's plans.
//! - **Bytes read** count, for each equation that launches, every operand its launches read, once (a launch
//!   split into several reads the operand in pieces), and every scratch buffer a later launch of the
//!   equation reads, each at its planned storage width. A live-bounded attention reads its keys and values
//!   at the live positions only. The bytes of the explicit state-commit copies are added: a commit that
//!   copies a cache back each step reads it.
//!
//! # What the budgets guard
//!
//! Both are held tight at what the programs cost now; the first row prints each target's cost and checks
//! the ceiling.
//!
//! - **Dispatches** are held tight. A launch added to a layer is over the budget, and a launch saved turns
//!   `a_layer_with_one_more_dispatch_is_over_budget` red (its extra launch no longer overruns), so this budget
//!   follows a saving down.
//! - **Bytes** are held tight too. Reading more than the budget turns
//!   `each_decode_layer_is_within_its_dispatch_and_byte_budget` red, and reading less (or raising the budget
//!   past what the plan reads) turns `no_decode_layer_byte_budget_has_slack` red, so this budget also follows
//!   a saving down.
//! - The byte figure is **derived from the plan, not measured**. It moves with the set of values an
//!   equation's launches read, a value's planned storage or shape, a scratch buffer's size and the
//!   state-commit copies. It does not move when a kernel reads more inside a launch, or when a split plan
//!   reads one operand again (an operand counts once per equation; a launch the split adds shows only in the
//!   dispatch count). The live reduction is not read from a kernel either: it comes from the graph's
//!   `KvBound::Live` and this file's `LIVE_POSITIONS`.

use std::collections::BTreeSet;

use poot_graph_ir::{
    Atom, BoundaryId, ElementwiseUnOp, Eqn, Export, Graph, KvBound, OpKind, ValueId,
};
use poot_graph_plan::staged::StagedProgram;
use poot_graph_plan::{CompileLimits, CompileOptions, Plan, Program, Source, value_ids};
use poot_models::model::{LogitRows, StepSpec};
use poot_models::test_support::dense::{Dense, Family, step};
use poot_tensor::DType;

#[path = "support/targets.rs"]
mod targets;

use targets::{RefTarget, reference_targets};

const CAPACITY: usize = 4096;
/// The decode position of the measured step: sixteen live positions.
const LIVE_POSITIONS: u64 = 16;

/// What one layer of the decode step costs on one target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LayerCost {
    dispatches: u64,
    bytes_read: u64,
}

/// One way a layer's cost is over its budget.
#[derive(Debug, PartialEq, Eq)]
enum Exceeded {
    Dispatches { cost: u64, budget: u64 },
    BytesRead { cost: u64, budget: u64 },
}

impl LayerCost {
    /// Every way this cost is over `budget`; empty when it fits.
    fn over(self, budget: LayerCost) -> Vec<Exceeded> {
        let mut exceeded = Vec::new();
        if self.dispatches > budget.dispatches {
            exceeded.push(Exceeded::Dispatches {
                cost: self.dispatches,
                budget: budget.dispatches,
            });
        }
        if self.bytes_read > budget.bytes_read {
            exceeded.push(Exceeded::BytesRead {
                cost: self.bytes_read,
                budget: budget.bytes_read,
            });
        }
        exceeded
    }
}

/// The budget of each reference target's layer, by the target's id.
fn budget(target: &str) -> LayerCost {
    // The seven BF16 projections of a layer are 31.46 MB of it; the rest are activations and the live keys
    // and values. Horizontal sibling contraction fusion, multi-arm post-projection row/RoPE/in-place KV
    // state-write fusion (-5 dispatches/layer), and cost-scored single-row reduction prologues into decode
    // GEMVs (-2 dispatches/layer on SPIR-V/Vulkan/PTX, -1 dispatch/layer on AMDGCN where the 768-WG BF16
    // Gate+Up combined GEMV declines redundant prologue work) bring each layer to 7-8 launches.
    let (dispatches, bytes_read) = match target {
        "spirv_vulkan" | "vulkan" => (7, 31_738_700),
        "amd_gcn" => (8, 31_742_796),
        "nvptx" => (7, 31_880_140),
        other => panic!("no decode budget for the reference target {other}"),
    };
    LayerCost {
        dispatches,
        bytes_read,
    }
}

/// Qwen3-0.6B's dimensions with `layers` layers, over a checkpoint stored as `dtype`, tracing one decode step.
fn decode_graph(layers: usize, dtype: DType) -> Graph {
    Dense::new(Family::Qwen3)
        .vocab(151936)
        .dims(1024, 3072, layers)
        .heads(16, 8)
        .head_dim(128)
        .max_positions(40960)
        .zeroed_model(dtype)
        .model
        .trace(
            &StepSpec::step(step(1, 1, CAPACITY, LogitRows::Last)),
            poot_graph_ir::TraceLimits::for_tests(),
        )
        .expect("Qwen3 traces a decode step")
}

fn compiled(graph: &Graph, target: &RefTarget) -> StagedProgram {
    let options = CompileOptions::new(CompileLimits::STANDARD);
    targets::compile_production(graph, &target.target, &options)
        .unwrap_or_else(|error| panic!("{}: the decode graph compiles: {error}", target.id))
}

/// The bytes of value `id` in the storage the plan chose for it.
fn value_bytes(program: &Program, id: ValueId) -> u64 {
    let storage = program.storage().storage(id).buffer_storage();
    let shape = &program.graph().aval(id).shape;
    let elems = storage
        .device_elems(shape)
        .unwrap_or_else(|| panic!("{id}: {shape:?} has no length in {storage:?}"));
    elems as u64 * storage.element().byte_width() as u64
}

/// The bytes the launches of `eqn` read ([the module's rule](self)).
fn equation_bytes(program: &Program, eqn: &Eqn, plan: &Plan) -> u64 {
    let Plan::Dispatches(plan) = plan else {
        return 0;
    };
    let operands = value_ids(eqn);
    let sources: BTreeSet<(u8, usize)> = plan
        .iter()
        .flat_map(|dispatch| dispatch.binding().reads())
        .map(|source| match *source {
            Source::Operand(operand) => (0, operand),
            Source::Scratch(scratch) => (1, scratch.index() as usize),
        })
        .collect();
    // A live-bounded attention reads only the live positions of its keys (operand 1) and values (operand 2).
    let live = matches!(&eqn.op, OpKind::Attention(attrs) if attrs.bound == KvBound::Live);
    sources
        .into_iter()
        .map(|(scratch, index)| {
            if scratch == 1 {
                return plan.scratch()[index].bytes();
            }
            let id = operands[index];
            let bytes = value_bytes(program, id);
            if live && (index == 1 || index == 2) {
                let positions = program.graph().aval(id).shape[2] as u64;
                bytes / positions * LIVE_POSITIONS
            } else {
                bytes
            }
        })
        .sum()
}

/// What a whole program costs a step.
fn program_cost(staged: &StagedProgram) -> LayerCost {
    let mut cost = LayerCost {
        dispatches: 0,
        bytes_read: 0,
    };
    for (_, _, program) in staged.stages() {
        for (eqn, plan) in program.planned() {
            cost.dispatches += plan.dispatches().len() as u64;
            cost.bytes_read += equation_bytes(program, eqn, plan);
        }
        for copy in &program.state_commit().copies {
            cost.bytes_read += value_bytes(program, copy.state_output);
        }
    }
    cost
}

/// One layer's cost on `target`: the three-layer program less the two-layer one.
fn layer_cost(two: &Graph, three: &Graph, target: &RefTarget) -> LayerCost {
    let two = program_cost(&compiled(two, target));
    let three = program_cost(&compiled(three, target));
    LayerCost {
        dispatches: three.dispatches - two.dispatches,
        bytes_read: three.bytes_read - two.bytes_read,
    }
}

/// `graph` with one more computation in every layer: the negation of the layer's last value, exported so
/// that nothing removes it. No other equation computes it, so it is a launch of its own.
fn with_one_more_launch_per_layer(graph: &Graph) -> Graph {
    let runs = graph
        .layer_runs()
        .expect("a traced decode graph is layer-tagged");
    // Insert from the last layer back, so the earlier layers' equation positions stay.
    let mut edit = graph.clone().edit();
    for run in runs.runs.iter().rev() {
        let last = graph.eqns()[run.end - 1].clone();
        let source = last.out;
        let meta = edit.values()[source].clone();
        let negated = edit.push_value(meta);
        edit.insert_eqn(
            run.end,
            Eqn {
                op: OpKind::Unary(ElementwiseUnOp::Neg),
                inputs: vec![Atom::Value(source)],
                out: negated,
                layer: last.layer,
            },
        );
        edit.push_export(Export {
            id: BoundaryId(negated),
            value: negated,
        });
    }
    edit.commit().expect("the edited decode graph is a graph")
}

/// Every reference target's decode layer fits its budget.
#[test]
fn each_decode_layer_is_within_its_dispatch_and_byte_budget() {
    let (two, three) = (decode_graph(2, DType::BF16), decode_graph(3, DType::BF16));
    let mut failures = Vec::new();
    for target in reference_targets() {
        let cost = layer_cost(&two, &three, &target);
        println!("{}: {cost:?}", target.id);
        let over = cost.over(budget(target.id));
        if !over.is_empty() {
            failures.push(format!("{}: {over:?}", target.id));
        }
    }
    assert!(failures.is_empty(), "over the decode budget: {failures:#?}");
}

/// A layer that gains one launch is over the dispatch budget. Mutation: raise any target's dispatch budget by
/// one; the layer with the extra launch fits it and this row is red.
#[test]
fn a_layer_with_one_more_dispatch_is_over_budget() {
    let (two, three) = (decode_graph(2, DType::BF16), decode_graph(3, DType::BF16));
    let (two, three) = (
        with_one_more_launch_per_layer(&two),
        with_one_more_launch_per_layer(&three),
    );
    for target in reference_targets() {
        let cost = layer_cost(&two, &three, &target);
        let budget = budget(target.id);
        let dispatches = Exceeded::Dispatches {
            cost: budget.dispatches + 1,
            budget: budget.dispatches,
        };
        assert!(
            cost.over(budget).contains(&dispatches),
            "{}: one more launch per layer must overrun by one: {cost:?} against {budget:?}",
            target.id
        );
    }
}

/// No reference target's byte budget carries slack: a saving in what a layer's plan reads turns this row red
/// until the budget is lowered with it. Mutation: raise any target's `bytes_read` budget by 1024 (or 1); the
/// target has slack and this row is red.
#[test]
fn no_decode_layer_byte_budget_has_slack() {
    let (two, three) = (decode_graph(2, DType::BF16), decode_graph(3, DType::BF16));
    let mut slack = Vec::new();
    for target in reference_targets() {
        let cost = layer_cost(&two, &three, &target);
        let budget = budget(target.id);
        if cost.bytes_read < budget.bytes_read {
            slack.push(format!(
                "{}: {} bytes of slack (cost {}, budget {})",
                target.id,
                budget.bytes_read - cost.bytes_read,
                cost.bytes_read,
                budget.bytes_read,
            ));
        }
    }
    assert!(slack.is_empty(), "decode byte budget has slack: {slack:#?}");
}

/// A layer that reads twice the bytes is over the byte budget: the same decode over an F32 checkpoint reads
/// every weight at twice the width. Mutation: double any target's byte budget; the F32 layer fits it and this
/// row is red.
#[test]
fn a_layer_reading_wider_weights_is_over_the_byte_budget() {
    let (two, three) = (decode_graph(2, DType::F32), decode_graph(3, DType::F32));
    for target in reference_targets() {
        let cost = layer_cost(&two, &three, &target);
        let budget = budget(target.id);
        println!("{} over F32: {cost:?}", target.id);
        assert!(
            cost.over(budget)
                .iter()
                .any(|over| matches!(over, Exceeded::BytesRead { .. })),
            "{}: a layer over F32 weights must overrun the byte budget: {cost:?} against {budget:?}",
            target.id
        );
    }
}
