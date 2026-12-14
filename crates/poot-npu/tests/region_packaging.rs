//! `package` for an NPU: the regions the planner groups an XDNA program into, bounded by the part's limits, and
//! the Intel NPU's one whole-graph region (POOT-1093 design section 4.2, POOT-1160). The grouping is
//! `poot-graph-plan`'s; the bounds it asks about are the NPU lowering's, so the rows compile through it.
//! Model-free.

use std::num::NonZeroU64;
use std::ops::Range;

use poot_codegen::KernelCode;
use poot_executor::RegionLoader;

use poot_graph_ir::{Builder, ElementwiseBinOp, Graph, Outputs, Slot, StateRole, TensorType};
use poot_graph_plan::{
    Capability, CompileLimits, CompileOptions, NpuTarget, PlanError, Program, Refusal, Region,
    Target, compile,
};
use poot_npu::{VpuRegionLoader, npu_lowering, region_link};
use poot_npu_artifacts::AieLimitRefusal;
use poot_target::RegionLimits;
use poot_target::{AieCaps, AieTargetId, Queried};

/// SYNTHETIC limits, roomy unless a row narrows one: not a device measurement (the NPU rows pin the
/// measured ones).
fn caps() -> AieCaps {
    AieCaps {
        target: AieTargetId::Xdna2,
        tile_local_bytes: Queried::Known(1 << 16),
        host_bindings: Queried::Known(8),
        instruction_bytes: Queried::Known(1 << 20),
        memory_budget_bytes: Queried::Known(1 << 30),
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
        step_widths: poot_target::StepWidths::NONE,
        matrix_units: AieTargetId::Xdna2.matrix_units(),
    }
}

fn compiled(g: &Graph, caps: AieCaps) -> Result<Program, poot_graph_plan::CompileError> {
    let target = Target::Npu(NpuTarget::Aie {
        target: AieTargetId::Xdna2,
        caps,
    });
    compile(
        g,
        &target,
        &CompileOptions {
            npu: Some(npu_lowering()),
            ..CompileOptions::new(CompileLimits::STANDARD)
        },
    )
}

/// `x` through `len` chained equations alternating add and mul by a constant `c`.
fn chain(len: usize) -> Graph {
    let b = Builder::for_tests();
    let shape = vec![2, 3];
    let x = b
        .slot_named(Slot::Activation, "x", TensorType::f32(shape.clone()))
        .unwrap();
    let c = b.constant("c", TensorType::f32(shape)).unwrap();
    let mut acc = x;
    for i in 0..len {
        let op = if i % 2 == 0 {
            ElementwiseBinOp::Add
        } else {
            ElementwiseBinOp::Mul
        };
        acc = b.binary(op, acc, c).unwrap();
    }
    b.finish(acc).unwrap()
}

/// `n` independent updates `next_i = state_i + x_i` of distinct shapes, each state carried to the next
/// step: nothing reads one equation's output but the program's own outputs, so every output is a write.
fn independent(n: usize) -> Graph {
    let b = Builder::for_tests();
    let mut states = Vec::new();
    let mut result = None;
    for i in 0..n {
        let ty = || TensorType::f32(vec![i + 1, 2]);
        let state = b
            .state_input(&format!("s{i}"), ty(), StateRole::Recurrent)
            .unwrap();
        let x = b
            .slot_named(Slot::Activation, &format!("x{i}"), ty())
            .unwrap();
        let next = b.binary(ElementwiseBinOp::Add, state, x).unwrap();
        result.get_or_insert(next);
        states.push((state, next));
    }
    b.finish(Outputs::new(result.unwrap()).with_state(&states))
        .unwrap()
}

fn refused(error: poot_graph_plan::CompileError) -> Refusal {
    match error {
        poot_graph_plan::CompileError::Plan(plan) => match *plan {
            PlanError::Refused(refusal) => *refusal,
            other => panic!("expected a typed refusal, got {other:?}"),
        },
        other => panic!("expected a planner refusal, got {other:?}"),
    }
}

fn members(program: &Program) -> Vec<Range<usize>> {
    program.regions().iter().map(Region::members).collect()
}

/// A chain of equations is one region: it reads the slot and the constant once, returns the last
/// value, and the five values in between exist only inside the artifact, so the buffer plan has exactly
/// one slot (the returned value) and not one per equation.
///
/// Mutation: in `plan_buffers` drop the `inside_region` skip. Every intermediate gets a slot and the
/// slot count is no longer one.
#[test]
fn a_chain_is_one_region_and_its_intermediates_have_no_buffer() {
    let program = compiled(&chain(6), caps()).unwrap();
    assert_eq!(members(&program), vec![0..6]);
    let region = &program.regions()[0];
    let g = program.graph();
    assert_eq!(region.reads().len(), 2, "the slot and the constant");
    assert_eq!(
        region.writes(),
        &[g.eqns()[5].out],
        "only the last value leaves"
    );
    assert_eq!(
        program.buffer_plan().slot_count(),
        1,
        "the five intermediates have no arena slot"
    );
}

/// A region closes where the next equation would break a bound: here the partition has 4 compute
/// tiles, so ten equations are three regions, and each region reads what the one before returned.
///
/// Mutation: drop the compute-tile bound in `validate_region_recipe`. The ten equations are one region.
#[test]
fn a_region_closes_where_the_next_equation_would_break_the_tile_bound() {
    let narrow = AieCaps {
        region: RegionLimits {
            compute_tiles: Queried::Known(4),
            ..caps().region
        },
        ..caps()
    };
    let program = compiled(&chain(10), narrow).unwrap();
    assert_eq!(members(&program), vec![0..4, 4..8, 8..10]);
    let g = program.graph();
    for pair in program.regions().windows(2) {
        let handed_on = pair[0].writes();
        assert_eq!(handed_on.len(), 1);
        assert!(
            pair[1].reads().contains(&handed_on[0]),
            "the next region reads what this one returned"
        );
        assert!(g.eqns()[pair[0].members().end - 1].out == handed_on[0]);
    }
}

/// The host streams the shim opens bound a region as well: every external read is a stream in and every
/// returned value a stream out. Five independent updates each read two values and return one.
///
/// Mutation: drop either host-stream bound in `validate_region_recipe`; the matching expectation below
/// finds one region of five equations.
#[test]
fn a_region_closes_where_the_next_equation_would_break_a_host_stream_bound() {
    let reads = AieCaps {
        region: RegionLimits {
            host_input_streams: Queried::Known(4),
            ..caps().region
        },
        ..caps()
    };
    let program = compiled(&independent(5), reads).unwrap();
    assert_eq!(members(&program), vec![0..2, 2..4, 4..5]);

    let writes = AieCaps {
        region: RegionLimits {
            host_output_streams: Queried::Known(1),
            ..caps().region
        },
        ..caps()
    };
    let program = compiled(&independent(5), writes).unwrap();
    assert_eq!(members(&program), vec![0..1, 1..2, 2..3, 3..4, 4..5]);
}

/// An equation that does not fit a region of its own is refused with a typed capability naming it and
/// the limit, never split into a fallback; a limit nobody measured refuses the same way.
///
/// Mutation: have `package` skip the single-equation check (push the region unchecked). The compile
/// succeeds and both expectations below fail.
#[test]
fn an_equation_that_fits_no_region_is_a_typed_refusal_naming_it() {
    let g = independent(2);
    let one_stream = AieCaps {
        region: RegionLimits {
            host_input_streams: Queried::Known(1),
            ..caps().region
        },
        ..caps()
    };
    let refusal = refused(compiled(&g, one_stream).unwrap_err());
    assert_eq!(refusal.eqn, g.eqns()[0].out);
    assert_eq!(
        refusal.missing,
        Capability::AieLimit(AieLimitRefusal::Exceeded {
            resource: "host input streams",
            needed: 2,
            available: 1
        })
    );

    let unmeasured = AieCaps {
        region: RegionLimits {
            compute_tiles: Queried::Unknown,
            ..caps().region
        },
        ..caps()
    };
    let refusal = refused(compiled(&g, unmeasured).unwrap_err());
    assert_eq!(
        refusal.missing,
        Capability::AieLimit(AieLimitRefusal::Unknown {
            limit: "compute tiles"
        })
    );
}

/// The tile-local memory bounds an equation as it bounds a region: a core's FIFO buffers must fit its
/// tile. An add of 6 elements takes 144 bytes whole (fits uncut at 144), cuts into runs down to 1 element
/// (24 bytes) when tighter, and is refused when even one element cannot fit (23 bytes). A single-row norm
/// of 6 columns (144 bytes) cannot be cut across columns, so it compiles at 144 and is refused at 143.
/// Both are the planner's refusal at compile, not a toolchain failure at load.
///
/// Mutation: drop the `validate_recipe_tile_local` call in `validate_region_recipe`. The compile
/// succeeds and the refusal expectation fails.
#[test]
fn an_equation_past_the_tile_memory_is_refused_at_compile() {
    let g = chain(1);
    let roomy = AieCaps {
        tile_local_bytes: Queried::Known(144),
        ..caps()
    };
    assert!(
        compiled(&g, roomy).is_ok(),
        "control: 144 bytes hold the add uncut"
    );
    let cuttable = AieCaps {
        tile_local_bytes: Queried::Known(24),
        ..caps()
    };
    assert!(
        compiled(&g, cuttable).is_ok(),
        "24 bytes hold the add cut into 6 runs of 1 element"
    );
    let too_tight = AieCaps {
        tile_local_bytes: Queried::Known(23),
        ..caps()
    };
    let refusal = refused(compiled(&g, too_tight).unwrap_err());
    assert_eq!(
        refusal.missing,
        Capability::AieLimit(AieLimitRefusal::Exceeded {
            resource: "link recipe tile-local bytes",
            needed: 144,
            available: 23
        })
    );
    // One row of RMSNorm of 6 columns with a weight needs 144 bytes and cannot be cut across columns.
    let single_row_norm = {
        let b = Builder::for_tests();
        let x = b.constant("x", TensorType::f32(vec![1, 6])).unwrap();
        let w = b.constant("w", TensorType::f32(vec![6])).unwrap();
        let out = poot_graph_ir::ops::rmsnorm(&b, x, w, 1e-5).unwrap();
        b.finish(out).unwrap()
    };
    assert!(
        compiled(&single_row_norm, roomy).is_ok(),
        "control: 144 bytes hold the single-row norm"
    );
    let tight_norm = AieCaps {
        tile_local_bytes: Queried::Known(143),
        ..caps()
    };
    let norm_refusal = refused(compiled(&single_row_norm, tight_norm).unwrap_err());
    assert_eq!(
        norm_refusal.missing,
        Capability::AieLimit(AieLimitRefusal::Exceeded {
            resource: "link recipe tile-local bytes",
            needed: 144,
            available: 143
        })
    );
}

/// A value the program publishes is returned even when a later equation of the region reads it: here
/// the first equation's output is carried state and feeds the second. The region links it tile to tile
/// and to the host.
#[test]
fn a_published_value_is_returned_and_still_feeds_the_next_equation_on_chip() {
    let b = Builder::for_tests();
    let shape = vec![2, 3];
    let x = b
        .slot_named(Slot::Activation, "x", TensorType::f32(shape.clone()))
        .unwrap();
    let state = b
        .state_input("s", TensorType::f32(shape), StateRole::Recurrent)
        .unwrap();
    let first = b.binary(ElementwiseBinOp::Add, x, state).unwrap();
    let second = b.binary(ElementwiseBinOp::Mul, first, x).unwrap();
    let g = b
        .finish(Outputs::new(second).with_state(&[(state, first)]))
        .unwrap();
    let program = compiled(&g, caps()).unwrap();
    assert_eq!(members(&program), vec![0..2]);
    let region = &program.regions()[0];
    assert_eq!(region.writes().len(), 2, "the carried state and the result");
    let (recipe, bodies) = region_link(&program, region).unwrap();
    assert_eq!(bodies.len(), 2);
    let first_fifo = recipe.tiles()[0].ports[2];
    assert_eq!(
        recipe.fifos()[first_fifo].consumers.len(),
        2,
        "the second tile and the host both read it"
    );
}

/// An Intel NPU's artifact is the whole graph: one region over every equation, reading the slot and the
/// constant once and returning only the last value; the values in between have no buffer, and the NPU
/// graph's arguments are exactly the region's reads and writes.
///
/// Mutation: return no region for `ArtifactGranularity::Graph` in `package`; the region list is empty.
#[test]
fn an_intel_npu_target_packages_the_whole_graph_as_one_region() {
    use poot_target::{VendorCompilerId, VpuCaps, VpuTargetId};
    use poot_tensor::DType;
    let b = Builder::for_tests();
    let shape = vec![2, 3];
    let x = b
        .slot_named(
            Slot::Activation,
            "x",
            TensorType::new(shape.clone(), DType::F16),
        )
        .unwrap();
    let c = b.constant("c", TensorType::new(shape, DType::F16)).unwrap();
    let mut acc = x;
    for i in 0..6 {
        let op = if i % 2 == 0 {
            ElementwiseBinOp::Add
        } else {
            ElementwiseBinOp::Mul
        };
        acc = b.binary(op, acc, c).unwrap();
    }
    let g = b.finish(acc).unwrap();
    let target = Target::Npu(NpuTarget::Vpu {
        target: VpuTargetId::Npu4,
        caps: VpuCaps {
            target: VpuTargetId::Npu4,
            compiler: Queried::Known(VendorCompilerId { major: 8, minor: 3 }),
            memory_budget_bytes: Queried::Unknown,
            narrowing: None,
            step_widths: poot_target::StepWidths::NONE,
        },
    });
    let program = compile(
        &g,
        &target,
        &CompileOptions {
            npu: Some(npu_lowering()),
            ..CompileOptions::new(CompileLimits::STANDARD)
        },
    )
    .unwrap();
    assert_eq!(members(&program), vec![0..6]);
    let region = &program.regions()[0];
    let graph = program.graph();
    assert_eq!(region.reads().len(), 2, "the slot and the constant");
    assert_eq!(region.writes(), &[graph.eqns()[5].out]);
    assert_eq!(program.buffer_plan().slot_count(), 1);
    // The graph the loader builds for the device has exactly the region's arguments and results.
    let compiled = VpuRegionLoader::new(VpuTargetId::Npu4)
        .compile_region(&program, region, NonZeroU64::new(1 << 20).unwrap())
        .expect("the loader assembles the region");
    let KernelCode::Vpu(artifact) = compiled.kernel.code() else {
        panic!("an Intel NPU region loads as a graph artifact");
    };
    assert_eq!(artifact.inputs().len(), region.reads().len());
    assert_eq!(artifact.outputs().len(), region.writes().len());
    assert_eq!(artifact.layers().len(), 6);
}

/// POOT-1456: an AIE core's shape ABI binds one row-width output, so `compile` fuses for it without side outputs
/// (`RowOutputs::Single`): the norm over a scaled input `r = x * c`, which a later gather reads too, is the
/// single-output norm region it planned before multi-output regions existed, and `r` stays its own equation. The
/// same graph fused for a GPU target writes `r` as the region's side output. Mutation: fuse every target with
/// `RowOutputs::Multiple` in `compile`; the AIE refuses the region, the pass reverts it whole, and the program
/// holds no row region.
#[test]
fn an_aie_target_fuses_its_row_regions_without_side_outputs() {
    use poot_graph_ir::{ElementwiseUnOp, OpKind, RedOp, Scalar};
    let b = Builder::for_tests();
    let x = b
        .slot_named(Slot::Activation, "x", TensorType::f32(vec![4, 8]))
        .unwrap();
    let c = b.constant("c", TensorType::f32(vec![4, 8])).unwrap();
    let r = b.binary(ElementwiseBinOp::Mul, x, c).unwrap();
    let ss = b
        .reduce(
            RedOp::Sum,
            b.binary(ElementwiseBinOp::Mul, r, r).unwrap(),
            1,
            true,
        )
        .unwrap();
    let mean = b
        .binary_scalar(
            ElementwiseBinOp::Add,
            b.binary_scalar(ElementwiseBinOp::Mul, ss, Scalar::F32(1.0 / 8.0))
                .unwrap(),
            Scalar::F32(1e-6),
        )
        .unwrap();
    let normed = b
        .binary(
            ElementwiseBinOp::Div,
            r,
            b.unary(ElementwiseUnOp::Sqrt, mean).unwrap(),
        )
        .unwrap();
    // Gathers read `r` and the normed rows after the norm: no row region takes a gather in.
    let ids = b
        .constant("ids", TensorType::new(vec![4], poot_tensor::DType::I32))
        .unwrap();
    let out = b
        .binary(
            ElementwiseBinOp::Add,
            b.gather(normed, 0, ids).unwrap(),
            b.gather(r, 0, ids).unwrap(),
        )
        .unwrap();
    let g = b.finish(out).unwrap();
    let gpu = Target::Gpu {
        backend: poot_target::Backend::SpirvVulkan,
        caps: poot_test_util::device_caps::default_caps_for(poot_target::Backend::SpirvVulkan),
    };
    let side_outputs = compile(&g, &gpu, &CompileOptions::new(CompileLimits::STANDARD))
        .expect("the GPU program compiles")
        .graph()
        .eqns()
        .iter()
        .filter(|eqn| matches!(eqn.op, OpKind::SideOutput { .. }))
        .count();
    assert_eq!(side_outputs, 1, "fused for a GPU, `r` is a side output");
    let program = compiled(&g, caps()).expect("the AIE program compiles");
    let ops: Vec<bool> = program
        .graph()
        .eqns()
        .iter()
        .map(|eqn| matches!(eqn.op, OpKind::FusedRow(_)))
        .collect();
    assert_eq!(ops.iter().filter(|&&row| row).count(), 1, "the norm region");
    assert!(
        program
            .graph()
            .eqns()
            .iter()
            .all(|eqn| !matches!(eqn.op, OpKind::SideOutput { .. })),
        "no side output on an AIE core"
    );
}
