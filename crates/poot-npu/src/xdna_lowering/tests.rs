//! POOT-664: the AIE sequential schedule is a choice inside the ordinary planner; what the NPU lowering adds is
//! the shape ABI and the limit checks. Model-free.

use std::num::NonZeroU64;
use std::path::PathBuf;

use crate::aie_kernel_handle;
use poot_codegen::{CodegenTarget, KernelCache};
use poot_graph_ir::RedOp;
use poot_graph_ir::{Builder, EditError, Eqn, Graph, TensorType};
use poot_graph_plan::{
    AieAbiRefusal, AieSchedule, Capability, CompileError, CompileLimits, CompileOptions,
    KernelChoice, NpuHandle, NpuLowering, NpuRegionRefusal, NpuTarget, Plan, PlanError, Program,
    Region, Target, compile,
};
use poot_kernelgen::{AieMultiply, ContractionTiling};
use poot_npu_artifacts::{
    AieAbiMismatch, AieArtifactError, AieBindError, AieBound, AieLimitRefusal, RecipeFault,
    check_aie_bindings,
};
use poot_target::RegionLimits;
use poot_target::{AieCaps, AieTargetId, Queried, TargetId, VpuCaps};
use poot_tensor::DType;

use super::contraction::{contraction_chunk_abi as contraction_abi, contraction_recipe};
use super::{aie_shape_abi, validate_linked_artifact};
use crate::test_support::{scripted_toolchain, single_tile_recipe};
use crate::{AieCompileError, FifoEnd, compile_aie, npu_lowering};

const AIE: TargetId = TargetId::Aie(AieTargetId::Xdna2);

fn aie_caps() -> AieCaps {
    // SYNTHETIC limits: roomy enough for a [2,3] kernel, not a device measurement.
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

/// A target nobody has measured: every bound unknown, so no plan that needs one is admitted.
fn unmeasured_caps() -> AieCaps {
    AieCaps {
        tile_local_bytes: Queried::Unknown,
        host_bindings: Queried::Unknown,
        instruction_bytes: Queried::Unknown,
        memory_budget_bytes: Queried::Unknown,
        region: RegionLimits {
            compute_tiles: Queried::Unknown,
            tile_input_channels: Queried::Unknown,
            tile_output_channels: Queried::Unknown,
            host_input_streams: Queried::Unknown,
            host_output_streams: Queried::Unknown,
            shim_transfer_loops: Queried::Unknown,
            shim_four_loop_repeats: Queried::Unknown,
            shim_loop_elements: Queried::Unknown,
            shim_stride_elements: Queried::Unknown,
            core_work_per_run: Queried::Unknown,
        },
        ..aie_caps()
    }
}

fn graph_of(build: impl FnOnce(&Builder) -> poot_graph_ir::Traced) -> Graph {
    let b = Builder::for_tests();
    let out = build(&b);
    b.finish(out).unwrap()
}

fn add_graph(a_shape: Vec<usize>, b_shape: Vec<usize>, dtype: DType) -> Graph {
    graph_of(|b| {
        let x = b.constant("a", TensorType::new(a_shape, dtype)).unwrap();
        let y = b.constant("b", TensorType::new(b_shape, dtype)).unwrap();
        b.binary(poot_graph_ir::ElementwiseBinOp::Add, x, y)
            .unwrap()
    })
}

fn last_eqn(g: &Graph) -> &poot_graph_ir::Eqn {
    g.eqns().last().expect("the graph has an equation")
}

#[derive(Debug)]
struct PlannedEqn {
    program: Program,
    choice: KernelChoice,
}

impl PlannedEqn {
    fn plan(&self) -> &Plan {
        self.program
            .planned()
            .last()
            .expect("the compiled graph has an equation")
            .1
    }
}

/// The ordinary planner entry for an AIE target carrying `caps`, routed through `compile`.
fn plan_aie_with(g: &Graph, caps: AieCaps) -> Result<PlannedEqn, PlanError> {
    let target = Target::Npu(NpuTarget::Aie {
        target: AieTargetId::Xdna2,
        caps,
    });
    let options = CompileOptions {
        npu: Some(npu_lowering()),
        ..CompileOptions::new(CompileLimits::STANDARD)
            .with_matmul_precision(poot_graph_ir::MatmulPrecision::Exact)
    };
    match compile(g, &target, &options) {
        Ok(program) => {
            let choice = {
                let (eqn, _) = program
                    .planned()
                    .last()
                    .expect("the compiled graph has an equation");
                program.kernel_choice(eqn).clone()
            };
            Ok(PlannedEqn { program, choice })
        }
        Err(CompileError::Plan(err)) => Err(*err),
        Err(other) => panic!("expected a plan result from compile, got {other:?}"),
    }
}

fn plan_aie(g: &Graph) -> Result<PlannedEqn, PlanError> {
    plan_aie_with(g, aie_caps())
}

fn aie_refusal(g: &Graph) -> Capability {
    match plan_aie(g) {
        Err(PlanError::Refused(refusal)) => {
            assert_eq!(refusal.target, AIE);
            refusal.missing
        }
        Err(other) => panic!("expected a typed refusal, got {other:?}"),
        Ok(_) => panic!("the equation must be refused for an AIE core"),
    }
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("poot-aie-plan-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// The planner positive: `plan_eqn` itself plans an F32 `[2,3]` add for an AIE target, as the ordinary
/// elementwise request under the serialized schedule on the existing plan types (one dispatch, one
/// invocation, a one-thread workgroup). The compiler links its body against the ABI derived from that
/// request, the ordinary handle wraps it, and a fake loader sees three ordered arguments and core
/// lengths `[6, 6, 6]`. A fake loader does not claim numerical execution or hardware.
/// Mutation: refuse the elementwise family in `plan_aie_eqn` or give `build_serialized` a GPU grid; the
/// plan or the dispatch-shape assertion fails.
#[test]
fn plan_eqn_plans_an_f32_add_under_the_aie_serialized_schedule_and_it_links() {
    let g = add_graph(vec![2, 3], vec![2, 3], DType::F32);
    let planned = plan_aie(&g).unwrap();
    let dispatch = planned.plan().single().expect("one dispatch");
    assert_eq!(dispatch.body().workgroup_size, [1, 1, 1]);
    assert_eq!(dispatch.launch().grid, [1, 1, 1]);
    assert!(dispatch.launch().meta.is_empty());

    let abi = aie_shape_abi(&planned.choice).unwrap();
    assert_eq!(abi.core_lengths(), vec![6, 6, 6]);
    // The ABI is read from the plan's own generation: the dimensions are the graph's, in order.
    for binding in abi.bindings() {
        assert_eq!(binding.dims(), &[2, 3]);
    }

    let dir = scratch("positive");
    let tc = scripted_toolchain(&dir, true);
    let cache = KernelCache::at(dir.join("cache"), CodegenTarget::AieCore);
    let compiled = compile_aie(
        &[dispatch.body().into()],
        &single_tile_recipe(AieTargetId::Xdna2, &abi),
        &tc,
        &cache,
        NonZeroU64::new(1 << 20).unwrap(),
    )
    .unwrap();
    validate_linked_artifact(&compiled.artifact, &aie_caps()).unwrap();
    let artifact = compiled.artifact.clone();
    let handle = aie_kernel_handle(compiled.artifact);
    assert_eq!(handle.target(), AIE);
    assert_eq!(handle.args().len(), 3);

    let dims = [2u64, 3];
    let bound = |writable| AieBound {
        storage: poot_target::BufferStorage::f32(),
        dims: &dims,
        writable,
    };
    assert_eq!(
        check_aie_bindings(&artifact, &[bound(false), bound(false), bound(true)]),
        Ok(())
    );
    assert_eq!(
        check_aie_bindings(&artifact, &[bound(true), bound(false), bound(false)]),
        Err(AieBindError::ReadOnlyWritten { index: 2 })
    );
}

/// A unary F32 equation plans for an AIE target as the ordinary request under the serialized schedule:
/// two bindings (the operand it reads, the output it writes), one loop over every element, and the op's
/// numerical contract carried in the choice, so the plan key tells `exp` from `tanh`.
/// Mutation: give `exp` the `tanh` contract in `AieOp::contract`; the contract assertion fails, and the
/// two plan keys no longer differ by more than the request.
#[test]
fn plan_eqn_plans_a_unary_f32_under_its_numerical_contract() {
    let unary = |op| {
        graph_of(|b| {
            let x = b.constant("x", TensorType::f32(vec![3, 4])).unwrap();
            b.unary(op, x).unwrap()
        })
    };
    let mut keys = Vec::new();
    for (op, id) in [
        (poot_graph_ir::ElementwiseUnOp::Exp, "f32-exp-software-v1"),
        (poot_graph_ir::ElementwiseUnOp::Tanh, "f32-tanh-software-v1"),
        (poot_graph_ir::ElementwiseUnOp::Neg, "f32-neg-v1"),
    ] {
        let planned = plan_aie(&unary(op)).unwrap();
        let KernelChoice::Serialized {
            contract, bindings, ..
        } = &planned.choice
        else {
            panic!("{op:?} is planned as a serialized schedule");
        };
        assert_eq!(contract.id, id);
        assert_eq!(
            bindings.iter().map(|b| b.writes).collect::<Vec<_>>(),
            [false, true]
        );
        // The buffers are bound at the graph's own dimensions.
        assert!(
            bindings
                .iter()
                .all(|b| b.dims == [3, 4] && b.accessed == 12)
        );
        let dispatch = planned.plan().single().expect("one dispatch");
        assert_eq!(dispatch.body().workgroup_size, [1, 1, 1]);
        assert_eq!(
            aie_shape_abi(&planned.choice).unwrap().core_lengths(),
            [12, 12]
        );
        keys.push(dispatch.key().to_string());
    }
    keys.sort();
    keys.dedup();
    assert_eq!(keys.len(), 3, "each op is its own kernel");
}

/// A last-axis reduction and a gather plan for an AIE target as the ordinary requests under the
/// serialized schedule, bound at the graph's own dimensions: the reduction's output keeps its unit
/// axis, the gather's index is an I32 buffer in an arena of its own, and the plan's contract is the
/// op's. Mutation: bind the gather's index as `ElementKind::F32` in `serialized_movement`, or take the
/// dimensions from the request instead of the graph in `build_serialized`; the assertions fail.
#[test]
fn plan_eqn_plans_a_row_reduction_and_a_gather_with_the_graphs_dimensions() {
    use poot_target::ElementKind;
    let sum = graph_of(|b| {
        let x = b.constant("x", TensorType::f32(vec![5, 8])).unwrap();
        b.reduce(RedOp::Sum, x, 1, true).unwrap()
    });
    let planned = plan_aie(&sum).unwrap();
    let KernelChoice::Serialized {
        contract, bindings, ..
    } = &planned.choice
    else {
        panic!("a row sum is planned as a serialized schedule");
    };
    assert_eq!(contract.id, "f32-row-sum-sequential-v1");
    let seen: Vec<_> = bindings.iter().map(|b| (&b.dims[..], b.accessed)).collect();
    assert_eq!(seen, [(&[5u64, 8][..], 40), (&[5u64, 1][..], 5)]);

    let gather = graph_of(|b| {
        let table = b.constant("table", TensorType::f32(vec![10, 3])).unwrap();
        let ids = b
            .constant("ids", TensorType::new(vec![4], DType::I32))
            .unwrap();
        b.gather(table, 0, ids).unwrap()
    });
    let planned = plan_aie(&gather).unwrap();
    let KernelChoice::Serialized {
        contract, bindings, ..
    } = &planned.choice
    else {
        panic!("a gather is planned as a serialized schedule");
    };
    assert_eq!(contract.id, "gather-copy-v1");
    let seen: Vec<_> = bindings
        .iter()
        .map(|b| (&b.dims[..], b.element, b.writes))
        .collect();
    assert_eq!(
        seen,
        [
            (&[10u64, 3][..], ElementKind::F32, false),
            (&[4u64][..], ElementKind::I32, false),
            (&[4u64, 3][..], ElementKind::F32, true),
        ]
    );
    let abi = aie_shape_abi(&planned.choice).unwrap();
    let arenas: Vec<_> = abi
        .arenas()
        .iter()
        .map(|a| (a.access(), a.element().kind(), a.elements()))
        .collect();
    assert_eq!(
        arenas,
        [
            (poot_target::ArgAccess::Read, ElementKind::F32, 30),
            (poot_target::ArgAccess::Read, ElementKind::I32, 4),
            (poot_target::ArgAccess::Write, ElementKind::F32, 12),
        ]
    );
}

/// A binary op over broadcast operands and one with an inline literal plan for an AIE target as the ordinary
/// requests under the serialized schedule: each operand is bound at its own dimensions, all of it read, a literal
/// binds nothing, and the contract is the op's. Two literals of one op are two kernels. Mutation: bind a broadcast
/// operand at the output's element count in `serialized_pointwise`; the shape ABI refuses the access past it.
#[test]
fn plan_eqn_plans_broadcast_and_literal_operands_at_their_own_dimensions() {
    use poot_graph_ir::{ElementwiseBinOp, Scalar};
    let bound = |planned: &PlannedEqn| {
        let KernelChoice::Serialized {
            contract, bindings, ..
        } = &planned.choice
        else {
            panic!("a binary op is planned as a serialized schedule");
        };
        let seen: Vec<(Vec<u64>, u64, bool)> = bindings
            .iter()
            .map(|b| (b.dims.clone(), b.accessed, b.writes))
            .collect();
        (contract.id, seen)
    };
    // Both operands broadcast, as the causal mask's comparison reads its positions and indices.
    let both = graph_of(|b| {
        let x = b.constant("x", TensorType::f32(vec![1, 4, 1])).unwrap();
        let y = b.constant("y", TensorType::f32(vec![1, 1, 6])).unwrap();
        b.binary(ElementwiseBinOp::Ge, x, y).unwrap()
    });
    assert_eq!(
        bound(&plan_aie(&both).unwrap()),
        (
            "f32-ge-v1",
            vec![
                (vec![1, 4, 1], 4, false),
                (vec![1, 1, 6], 6, false),
                (vec![1, 4, 6], 24, true),
            ]
        )
    );
    // A trailing operand, repeated along the leading axes.
    let trailing = add_graph(vec![2, 3, 4], vec![4], DType::F32);
    assert_eq!(
        bound(&plan_aie(&trailing).unwrap()),
        (
            "f32-add-sub-aie2p-v1",
            vec![
                (vec![2, 3, 4], 24, false),
                (vec![4], 4, false),
                (vec![2, 3, 4], 24, true),
            ]
        )
    );
    let scaled = |value: f32| {
        graph_of(|b| {
            let x = b.constant("x", TensorType::f32(vec![3, 4])).unwrap();
            b.binary_scalar(ElementwiseBinOp::Mul, x, Scalar::F32(value))
                .unwrap()
        })
    };
    let eighth = plan_aie(&scaled(0.125)).unwrap();
    assert_eq!(
        bound(&eighth),
        (
            "f32-mul-rne-v1",
            vec![(vec![3, 4], 12, false), (vec![3, 4], 12, true)]
        )
    );
    assert_eq!(
        aie_shape_abi(&eighth.choice).unwrap().core_lengths(),
        [12, 12]
    );
    let quarter = plan_aie(&scaled(0.25)).unwrap();
    let key = |planned: &PlannedEqn| {
        planned
            .plan()
            .single()
            .expect("one dispatch")
            .key()
            .to_string()
    };
    assert_ne!(
        key(&eighth),
        key(&quarter),
        "each literal is its own kernel"
    );
}

/// A cast of BF16 or I32 to F32 plans for an AIE target under the serialized schedule: the source bound as
/// stored, the contract exact. Mutation: bind the BF16 source as `ElementKind::F32` in `serialized_cast`; the
/// element assertion fails.
#[test]
fn plan_eqn_plans_the_casts_to_f32_under_exact_contracts() {
    use poot_target::ElementKind;
    for (from, element, id) in [
        (DType::BF16, ElementKind::Bf16, "bf16-widen-v1"),
        (DType::I32, ElementKind::I32, "i32-to-f32-exact-v1"),
    ] {
        let g = graph_of(|b| {
            let x = if from == DType::I32 {
                b.slot_ranged(
                    poot_graph_ir::Slot::Activation,
                    TensorType::new(vec![3, 4], from),
                    poot_graph_ir::IndexRange::below(1024).unwrap(),
                )
                .unwrap()
            } else {
                b.constant("x", TensorType::new(vec![3, 4], from)).unwrap()
            };
            b.cast(x, DType::F32).unwrap()
        });
        let planned = plan_aie(&g).unwrap();
        let KernelChoice::Serialized {
            contract, bindings, ..
        } = &planned.choice
        else {
            panic!("a cast is planned as a serialized schedule");
        };
        assert_eq!(contract.id, id);
        assert_eq!(contract.bound, poot_kernelgen::ErrorBound::Exact);
        let seen: Vec<_> = bindings
            .iter()
            .map(|b| (&b.dims[..], b.element, b.accessed, b.writes))
            .collect();
        assert_eq!(
            seen,
            [
                (&[3u64, 4][..], element, 12, false),
                (&[3u64, 4][..], ElementKind::F32, 12, true),
            ]
        );
        assert_eq!(
            planned
                .plan()
                .single()
                .expect("one dispatch")
                .body()
                .workgroup_size,
            [1, 1, 1]
        );
    }
}

/// The same ordinary request path refuses what has no serialized schedule, each with the planner's own
/// typed refusal: a literal outside the op's contract domain, a non-F32 element, a cast to anything but F32, a
/// family the generator has no loop for, an op not proved on the core. Mutation: make `serialized_schedule` fall
/// back to the GPU generator, drop its literal-domain check, or plan every AIE cast as `BF16` to F32; the matching
/// row returns `Ok`.
#[test]
fn plan_eqn_refuses_for_aie_what_has_no_serialized_schedule() {
    let kernel_gen = |capability: Capability| match capability {
        Capability::KernelGen(poot_kernelgen::KernelGenError::Unsupported { request, reason }) => {
            (request, reason)
        }
        other => panic!("expected a generator refusal, got {other:?}"),
    };
    for literal in [f32::INFINITY, f32::NAN] {
        let g = graph_of(|b| {
            let x = b.constant("x", TensorType::f32(vec![2, 3])).unwrap();
            b.binary_scalar(
                poot_graph_ir::ElementwiseBinOp::Add,
                x,
                poot_graph_ir::Scalar::F32(literal),
            )
            .unwrap()
        });
        assert!(
            kernel_gen(aie_refusal(&g)).1.contains("literal operand"),
            "{literal}"
        );
    }
    for (from, to) in [
        (DType::F32, DType::BF16),
        (DType::F32, DType::F16),
        (DType::F16, DType::F32),
    ] {
        let g = graph_of(|b| {
            let x = b.constant("x", TensorType::new(vec![2, 4], from)).unwrap();
            b.cast(x, to).unwrap()
        });
        assert_eq!(
            aie_refusal(&g),
            Capability::DtypeLowering,
            "{from:?} to {to:?}"
        );
    }
    let ints = add_graph(vec![2, 3], vec![2, 3], DType::I32);
    assert_eq!(kernel_gen(aie_refusal(&ints)).0, "serialized_schedule");
    // A reduction over a leading axis is lowered by `compile` (`lower_nonlast_reduces`) into a
    // transpose + last-axis reduce, which AIE plans cleanly.
    let leading = graph_of(|b| {
        let x = b.constant("x", TensorType::f32(vec![2, 3])).unwrap();
        b.reduce(RedOp::Sum, x, 0, false).unwrap()
    });
    assert!(
        plan_aie(&leading).is_ok(),
        "compile lowers non-last-axis reduce for AIE"
    );
    // A half-precision reduction is not a row of F32 words.
    let bf16_rows = graph_of(|b| {
        let x = b
            .constant("x", TensorType::new(vec![2, 3], DType::BF16))
            .unwrap();
        b.reduce(RedOp::Sum, x, 1, false).unwrap()
    });
    assert_eq!(kernel_gen(aie_refusal(&bf16_rows)).0, "serialized_schedule");
    // An F16 scatter update is refused for its dtype on AIE (only F32, BF16, I32 lower).
    let f16_scatter = graph_of(|b| {
        let base = b
            .constant("base", TensorType::new(vec![4, 2], DType::F16))
            .unwrap();
        let src = b
            .constant("src", TensorType::new(vec![2, 2], DType::F16))
            .unwrap();
        let inv = b
            .constant("inv", TensorType::new(vec![2], DType::I32))
            .unwrap();
        b.scatter_update(base, src, inv).unwrap()
    });
    assert_eq!(aie_refusal(&f16_scatter), Capability::DtypeLowering);
    // Stochastic RNG has no AIE lowering and is refused as GPU-only.
    let rng = graph_of(|b| {
        let seed = b
            .constant("seed", TensorType::new(vec![2], DType::I32))
            .unwrap();
        b.random_uniform(seed, 4).unwrap()
    });
    assert_eq!(aie_refusal(&rng), Capability::GpuOnly);
    // A collective is a cut between stage programs on every target.
    let reduce = graph_of(|b| {
        let x = b.constant("x", TensorType::f32(vec![2, 3])).unwrap();
        b.all_reduce(x, RedOp::Sum, 0).unwrap()
    });
    assert!(matches!(
        aie_refusal(&reduce),
        Capability::CollectiveInStage
    ));
}

/// A lowering that reads GPU capabilities (a shipped GPU template, the expert grouping) is a typed
/// [`Capability::GpuOnly`] refusal for an AIE target, through the ordinary planner, on a deliberately
/// unsupported fixture: the AIE target has no `DeviceCaps` to read, and the refusal names the target.
/// Mutation: dispatch the family to its GPU planner for an AIE target (give `plan_aie_eqn` a `moe` arm that
/// plans with a fixture `DeviceCaps`); the grouping is planned as a GPU kernel and the row returns `Ok`.
#[test]
fn a_gpu_only_lowering_is_a_typed_refusal_for_an_aie_target() {
    let template = graph_of(|b| {
        let seed = b
            .constant("seed", TensorType::new(vec![2], DType::I32))
            .unwrap();
        b.random_uniform(seed, 4).unwrap()
    });
    assert_eq!(aie_refusal(&template), Capability::GpuOnly);
    // The expert grouping of the routed MoE rows is a GPU kernel too: refused by name.
    let grouping = graph_of(|b| {
        let ids = b
            .constant("ids", TensorType::new(vec![6], DType::I32))
            .unwrap();
        b.expert_group(ids, 4, 2).unwrap()
    });
    assert_eq!(aie_refusal(&grouping), Capability::GpuOnly);
}

/// XDNA2's tile memory and region limits as the device reports them, for the tiling rows: the numbers the
/// hardware rows pin (`XdnaDevice::open`, `REGION_LIMITS`).
fn xdna_like_caps() -> AieCaps {
    AieCaps {
        tile_local_bytes: Queried::Known(64 * 1024 - 1024),
        host_bindings: Queried::Known(5),
        ..aie_caps()
    }
}

fn matmul_graph(a: Vec<usize>, b_shape: Vec<usize>, dtype: DType) -> Graph {
    graph_of(|b| {
        let x = b.constant("a", TensorType::new(a, dtype)).unwrap();
        let w = b.constant("b", TensorType::new(b_shape, dtype)).unwrap();
        b.matmul(x, w).unwrap()
    })
}

/// The tiling the planner chose for `[m, k] x [k, n]`, as (tiles, steps).
fn planned_tiling([m, k, n]: [usize; 3]) -> (usize, usize) {
    let g = matmul_graph(vec![m, k], vec![k, n], DType::F32);
    let planned = plan_aie_with(&g, xdna_like_caps()).unwrap();
    let KernelChoice::Serialized {
        schedule: AieSchedule::Contraction(contraction),
        bindings,
        ..
    } = &planned.choice
    else {
        panic!(
            "a matmul plans as a contraction, not {}",
            planned.choice.label()
        );
    };
    let tiling = contraction.tiling;
    assert_eq!(contraction.carried.is_some(), tiling.steps() > 1);
    // The bindings are the whole tensors, whatever part of them one core sees.
    let dims: Vec<&[u64]> = bindings.iter().map(|b| b.dims.as_slice()).collect();
    let (m, k, n) = (m as u64, k as u64, n as u64);
    assert_eq!(dims, [[m, k], [k, n], [m, n]]);
    (tiling.tiles(), tiling.steps())
}

/// POOT-1283: the NPU's lowering cuts a contraction as little as the tile memory allows: one tile and one run
/// when the three FIFO pairs fit its 64512 bytes; runs of `K` when only `K` is too long for them; a split of
/// `N` over tiles when the output of one tile is. The byte counts are the recipe's: each of a tile's three
/// FIFOs is double buffered, `8 (M K' + K' N' + M N')` bytes. `[32, 64] x [64, 32]` is exactly 32 x 64 x 8
/// + 64 x 32 x 8 + 32 x 32 x 8 = 40960 bytes.
///
/// Mutation: prefer more tiles over more runs in `choose_tiling` (swap the two loops' order); `[8, 512] x
/// [512, 64]` reads (4, 2).
#[test]
fn a_contraction_is_cut_only_as_far_as_the_tile_memory_requires() {
    assert_eq!(planned_tiling([32, 64, 32]), (1, 1));
    // 8 (8 K' + 64 K' + 8 * 64) <= 64512 holds up to K' = 104, and 64 is the largest divisor of 1024 there.
    assert_eq!(planned_tiling([8, 1024, 64]), (1, 16));
    // Fewer runs would need more tiles: 4 tiles in 2 runs fit too, and are not preferred.
    assert_eq!(planned_tiling([8, 512, 64]), (1, 8));
    // One tile's output alone is 64 x 512 x 8 bytes: N splits, and 8 tiles are the fewest divisors of 512
    // that leave room for a run.
    let (tiles, steps) = planned_tiling([64, 64, 512]);
    assert_eq!((tiles, steps), (8, 4));
    // Prime M = 8191 (> 4096) and prime K = 8191 cannot be cut across invocations, tiles, or runs: no tiling exists.
    let refused = matmul_graph(vec![8191, 8191], vec![8191, 4], DType::F32);
    match plan_aie_with(&refused, xdna_like_caps()) {
        Err(PlanError::Refused(refusal)) => assert_eq!(refusal.missing, Capability::AieSchedule),
        other => panic!(
            "expected the AieSchedule refusal, got {:?}",
            other.map(|planned| planned.choice.label())
        ),
    }
}

/// POOT-1283: the shim DMA's bounds are on the loops the link driver passes it, not on a merged form of them.
/// A transfer that is one run of consecutive elements has no bound; in any other, every loop inside the
/// outermost one is at most 1023 elements, and the outermost is not bounded.
///
/// - `[8, 2048] x [2048, 2048]`: each tile's `B` window is 128 runs of 16 rows of 256 columns. Its two outer
///   loops continue one another (2048 rows in all), and the shim is still handed 16 and 128. Four tiles fit the
///   tile memory too, at more work each than a run may take.
/// - `[64, 2048] x [2048, 512]`: the same over 8 tiles.
/// - `[1100, 1] x [1, 8]`: each tile's output window is two loops, 1100 rows of 4 columns; the outer one is
///   past 1023 and not bounded.
/// - `[2000, 4] x [4, 1]`: `A`'s window has its 2000 rows inside another loop in every tiling that fits
///   the tile, so there is none.
///
/// Mutation: bound the two innermost merged loops (merge a loop into the one inside it where it continues
/// it, then bound two); `[8, 2048] x [2048, 2048]` is refused. Mutation: bound the two innermost loops of
/// every transfer; `[1100, 1] x [1, 8]` is refused.
#[test]
fn the_shim_bounds_are_on_the_loops_the_driver_passes() {
    assert_eq!(planned_tiling([8, 2048, 2048]), (8, 128));
    assert_eq!(planned_tiling([64, 2048, 512]), (8, 128));
    assert_eq!(planned_tiling([1100, 1, 8]), (2, 1));
    // Prime M = 5003 (> MAX_INVOCATIONS) with K = 8192 (too wide for Mode M) has no tiling.
    assert_eq!(matmul_refusal([5003, 8192, 1]), Capability::AieSchedule);
}

/// POOT-1283: the transfers on each side of the shim's loop bound, as `aiecc` was measured to take them
/// (`REGION_LIMITS`). The second is the one a merged view gets wrong: its two outer loops continue one
/// another (2048 runs of 4 elements, 8 apart), which would make it two loops with an unbounded outer one, and
/// `aiecc` refuses it as the three loops it is given.
///
/// Mutation: bound the merged loops in `validate_shim_transfer`; the second transfer is admitted.
#[test]
fn a_shim_transfer_is_bounded_by_the_loops_it_has() {
    let verdict = |sizes, strides| {
        super::validate_shim_transfer(
            crate::DmaWindow {
                offset: 0,
                sizes,
                strides,
            },
            &xdna_like_caps(),
        )
    };
    let too_long = Err(AieLimitRefusal::Exceeded {
        resource: "shim transfer loop elements",
        needed: 1024,
        available: 1023,
    });
    assert_eq!(verdict([1, 2, 1023, 4], [0, 8184, 8, 1]), Ok(()));
    assert_eq!(verdict([1, 2, 1024, 4], [0, 8192, 8, 1]), too_long);
    // Two loops: the inner one is bounded, the outer one is not.
    assert_eq!(verdict([1, 1, 65536, 4], [0, 0, 8, 1]), Ok(()));
    assert_eq!(verdict([1, 1, 4, 1024], [0, 0, 2052, 1]), too_long);
    // One strided loop, and one run of consecutive elements of any shape.
    assert_eq!(verdict([1, 1, 1, 1023], [0, 0, 0, 3]), Ok(()));
    assert_eq!(verdict([1, 1, 1, 1024], [0, 0, 0, 3]), too_long);
    assert_eq!(verdict([1, 3, 3, 2000], [0, 6000, 2000, 1]), Ok(()));
    // Four loops: the outermost runs at most 64 times, even as one run of consecutive elements, and the
    // three inside it keep the inner bound. A loop of one element is none, so three may run any number.
    let repeats = |needed| {
        Err(AieLimitRefusal::Exceeded {
            resource: "shim four-loop repeats",
            needed,
            available: 64,
        })
    };
    assert_eq!(verdict([64, 2, 512, 8], [8192, 8, 16, 1]), Ok(()));
    assert_eq!(verdict([65, 2, 512, 8], [8192, 8, 16, 1]), repeats(65));
    assert_eq!(verdict([65, 2, 2, 4], [16, 8, 4, 1]), repeats(65));
    assert_eq!(verdict([2, 1024, 8, 8], [1 << 16, 8, 64, 1]), too_long);
    assert_eq!(verdict([128, 1, 512, 8], [8192, 0, 16, 1]), Ok(()));
    let unmeasured = crate::DmaWindow {
        offset: 0,
        sizes: [2, 2, 2, 4],
        strides: [64, 24, 8, 1],
    };
    let mut caps = xdna_like_caps();
    caps.region.shim_four_loop_repeats = Queried::Unknown;
    assert_eq!(
        super::validate_shim_transfer(unmeasured, &caps),
        Err(AieLimitRefusal::Unknown {
            limit: "shim four-loop repeats"
        })
    );
    caps = xdna_like_caps();
    caps.region.shim_transfer_loops = Queried::Known(3);
    assert_eq!(
        super::validate_shim_transfer(unmeasured, &caps),
        Err(AieLimitRefusal::Exceeded {
            resource: "shim transfer loops",
            needed: 4,
            available: 3,
        })
    );
}

/// A matmul `[m, k] x [k, n]` of an F32 `A` and a `B` stored as `weight`, compiled for the XDNA2-like target
/// under `policy`.
fn compiled_matmul(
    extents: [usize; 3],
    weight: DType,
    policy: poot_graph_ir::MatmulPrecision,
) -> Result<poot_graph_plan::Program, poot_graph_plan::CompileError> {
    compiled_matmul_with(extents, weight, policy, xdna_like_caps(), npu_lowering())
}

/// [`compiled_matmul`] for a target of `caps` whose lowering is `npu`.
fn compiled_matmul_with(
    [m, k, n]: [usize; 3],
    weight: DType,
    policy: poot_graph_ir::MatmulPrecision,
    caps: AieCaps,
    npu: NpuHandle,
) -> Result<poot_graph_plan::Program, poot_graph_plan::CompileError> {
    let g = graph_of(|b| {
        let x = b.constant("a", TensorType::f32(vec![m, k])).unwrap();
        let w = b
            .constant("b", TensorType::new(vec![k, n], weight))
            .unwrap();
        b.matmul(x, w).unwrap()
    });
    let target = Target::Npu(NpuTarget::Aie {
        target: AieTargetId::Xdna2,
        caps,
    });
    poot_graph_plan::compile(
        &g,
        &target,
        &poot_graph_plan::CompileOptions {
            npu: Some(npu),
            ..poot_graph_plan::CompileOptions::new(poot_graph_plan::CompileLimits::STANDARD)
        }
        .with_matmul_precision(policy),
    )
}

/// POOT-1696: a fit refusal of the matrix unit is reported by its own cause where the matmul has no other
/// schedule (a BF16 `B`): `AieSchedule` where no cut fits, the limit where every cut that fits is past it. The
/// same refusal leaves an F32 `B` exact where the scalar schedule fits.
///
/// No tiling of the unit fits the first three shapes. `[4, 8, 8128]`: 8128 columns over at most 15 tiles leave
/// a tile at least 1016, whose bf16 `B` and F32 output, each double buffered, are past its 64 KiB.
/// `[1020, 8, 8]`: `M` is not cut, and its F32 `A` alone, double buffered, is past them. `[36, 520, 1000]` is a
/// shape of the POOT-1665 review. The last case is a limit: a tile of `[4, 8, 8]` does 320 units of work and
/// the target takes 256.
///
/// Mutation: drop the scalar-schedule condition in `aie_matrix_unit_runs` (fall back on every fit refusal):
/// every BF16 case is refused as `DtypeLowering`, the old report. Mutation: fall back on `AieSchedule` alone:
/// the F32 matmul past the work limit is refused instead of running exactly.
#[test]
fn a_matrix_unit_fit_refusal_is_reported_by_its_own_cause() {
    use poot_graph_ir::MatmulPrecision;
    // Non-multiple-of-8 K or N, or prime M > MAX_INVOCATIONS with K too wide to fit Mode M.
    for extents in [[4, 12, 8], [4, 16, 12], [5003, 8192, 8]] {
        assert_eq!(
            compile_refusal(compiled_matmul(
                extents,
                DType::BF16,
                MatmulPrecision::DEFAULT
            )),
            Capability::AieSchedule,
            "{extents:?}"
        );
    }
    let mut short = xdna_like_caps();
    short.region.core_work_per_run = Queried::Known(64);
    let limited = |weight| {
        compiled_matmul_with(
            [1, 8, 16],
            weight,
            MatmulPrecision::DEFAULT,
            short,
            npu_lowering(),
        )
    };
    assert_eq!(
        compile_refusal(limited(DType::BF16)),
        Capability::AieLimit(AieLimitRefusal::Exceeded {
            resource: "core work per run",
            needed: 80,
            available: 64,
        })
    );
    // The scalar schedule cuts the 16 columns over 4 tiles of 4, under the limit, which the matrix unit's whole
    // fragments of 8 cannot.
    assert_eq!(
        contraction_of(&limited(DType::F32).expect("the scalar schedule fits")),
        (
            poot_graph_ir::OperandPrecision::Exact,
            AieMultiply::ScalarF32,
            (4, 1)
        )
    );
}

/// The real lowering, except that the matrix unit's tiling comes back as a link recipe built wrong: the fault the
/// real one reports as [`AieAbiRefusal::Recipe`], which no shape reaches.
#[derive(Debug)]
struct FaultyMatrixUnit(NpuHandle);

/// The fault [`FaultyMatrixUnit`] answers with.
fn recipe_fault() -> Capability {
    Capability::AieAbi(AieAbiRefusal::Recipe(AieAbiMismatch::Recipe(
        RecipeFault::HostToHost { fifo: 3 },
    )))
}

impl NpuLowering for FaultyMatrixUnit {
    fn finalize_serialized(&self, choice: &KernelChoice, caps: &AieCaps) -> Result<(), Capability> {
        self.0.lowering().finalize_serialized(choice, caps)
    }

    fn tile_contraction(
        &self,
        extents: [usize; 4],
        multiply: AieMultiply,
        target: AieTargetId,
        caps: &AieCaps,
    ) -> Result<ContractionTiling, Capability> {
        match multiply {
            AieMultiply::Bf16Fragments { .. } | AieMultiply::Bf16FragmentsTransposed { .. } => {
                Err(recipe_fault())
            }
            AieMultiply::ScalarF32 | AieMultiply::ScalarTransposed { .. } => self
                .0
                .lowering()
                .tile_contraction(extents, multiply, target, caps),
        }
    }

    fn tile_serialized(
        &self,
        request: &poot_kernelgen::KernelRequest,
        bindings: &[poot_kernelgen::SerializedBinding],
        target: AieTargetId,
        caps: &AieCaps,
    ) -> Result<Option<poot_kernelgen::AieRunTiling>, Capability> {
        self.0
            .lowering()
            .tile_serialized(request, bindings, target, caps)
    }

    fn region_fits(
        &self,
        graph: &Graph,
        plans: &[Plan],
        region: &Region,
        target: AieTargetId,
        caps: &AieCaps,
    ) -> Result<(), Capability> {
        self.0
            .lowering()
            .region_fits(graph, plans, region, target, caps)
    }

    fn narrow(&self, graph: &Graph, caps: &VpuCaps) -> Result<Graph, EditError> {
        self.0.lowering().narrow(graph, caps)
    }

    fn form_native_ops(&self, graph: &Graph) -> Result<Graph, EditError> {
        self.0.lowering().form_native_ops(graph)
    }

    fn supports_eqn(&self, graph: &Graph, eqn: &Eqn, caps: &VpuCaps) -> Result<(), Capability> {
        self.0.lowering().supports_eqn(graph, eqn, caps)
    }

    fn check_region(
        &self,
        graph: &Graph,
        region: &Region,
        caps: &VpuCaps,
    ) -> Result<(), NpuRegionRefusal> {
        self.0.lowering().check_region(graph, region, caps)
    }
}

/// POOT-1696: a fault in the matrix unit's link recipe is a refusal of the matmul with that cause, not a reason
/// to run it exactly: an F32 `B`, which the scalar schedule would run, and a BF16 one, which it would not, report
/// the same fault. Under `Exact` the unit is never asked, so the F32 matmul compiles.
///
/// Mutation: fall back on every refusal in `aie_matrix_unit_runs` where the scalar schedule reads the operands:
/// the F32 matmul compiles exact with no word of the fault.
#[test]
fn a_matrix_unit_recipe_fault_is_not_a_reason_to_run_exactly() {
    use poot_graph_ir::MatmulPrecision;
    let faulty = || NpuHandle::new(FaultyMatrixUnit(npu_lowering()));
    for weight in [DType::F32, DType::BF16] {
        assert_eq!(
            compile_refusal(compiled_matmul_with(
                [16, 64, 32],
                weight,
                MatmulPrecision::DEFAULT,
                xdna_like_caps(),
                faulty()
            )),
            recipe_fault(),
            "{weight:?}"
        );
    }
    compiled_matmul_with(
        [16, 64, 32],
        DType::F32,
        MatmulPrecision::Exact,
        xdna_like_caps(),
        faulty(),
    )
    .expect("the exact matmul never asks the matrix unit");
}

/// The precision, multiply and (tiles, runs) of the one matmul of `program`.
fn contraction_of(
    program: &poot_graph_plan::Program,
) -> (
    poot_graph_ir::OperandPrecision,
    poot_kernelgen::AieMultiply,
    (usize, usize),
) {
    let [eqn] = program.graph().eqns() else {
        panic!("one matmul: {:?}", program.graph().eqns());
    };
    let KernelChoice::Serialized {
        schedule: AieSchedule::Contraction(contraction),
        ..
    } = program.kernel_choice(eqn)
    else {
        panic!("a contraction: {:?}", program.kernel_choice(eqn));
    };
    (
        eqn.op.operand_precision().unwrap_or_default(),
        contraction.multiply,
        (contraction.tiling.tiles(), contraction.tiling.steps()),
    )
}

/// The refusal `compile` answers with.
fn compile_refusal(
    compiled: Result<poot_graph_plan::Program, poot_graph_plan::CompileError>,
) -> Capability {
    match compiled {
        Err(poot_graph_plan::CompileError::Plan(plan)) => match *plan {
            PlanError::Refused(refusal) => refusal.missing,
            other => panic!("expected a typed refusal, got {other:?}"),
        },
        other => panic!("expected a planner refusal, got {:?}", other.map(|_| ())),
    }
}

/// POOT-1665, POOT-1666: under the default operand-precision policy the precision pass narrows an AIE matmul
/// to bf16 wherever the matrix unit's schedule plans it (an F32 `A` over a BF16 or an F32 `B` to F32, and a
/// BF16 `A` over a BF16 `B` to BF16), and the planner puts it on the unit; under `Exact`, or where no tiling
/// cuts into whole fragments, an F32 matmul keeps the scalar schedule. A BF16 operand has no schedule off the
/// unit: read exactly it is refused as `DtypeLowering`, and one the unit cannot cut is refused with the unit's
/// own refusal.
///
/// Mutation: answer `None` for an AIE target in `Target::fragment_units`: the BF16 weight is refused as
/// `DtypeLowering` where the first case expects the matrix unit's schedule. Mutation: answer `Ok(true)` in
/// `aie_matrix_unit_runs` without planning: the 6 x 16 x 8 F32 matmul is narrowed and refused as `AieSchedule`
/// instead of staying exact.
#[test]
fn a_narrowed_matmul_plans_on_the_aie_matrix_unit() {
    use poot_graph_ir::{FragmentDtype, MatmulPrecision, OperandPrecision};
    use poot_kernelgen::{AieMultiply, FragmentOperand};
    let fragments = |b| AieMultiply::Bf16Fragments {
        a: FragmentOperand::F32,
        b,
        out: FragmentOperand::F32,
    };
    let narrow = OperandPrecision::Narrow(FragmentDtype::Bf16);
    for (weight, operand) in [
        (DType::BF16, FragmentOperand::Bf16),
        (DType::F32, FragmentOperand::F32),
    ] {
        let program = compiled_matmul([16, 64, 32], weight, MatmulPrecision::DEFAULT).unwrap();
        assert_eq!(
            contraction_of(&program),
            (narrow, fragments(operand), (1, 1)),
            "{weight:?}"
        );
    }
    let program = compiled_matmul([16, 64, 32], DType::F32, MatmulPrecision::Exact).unwrap();
    assert_eq!(
        contraction_of(&program),
        (OperandPrecision::Exact, AieMultiply::ScalarF32, (1, 1)),
    );
    // `K` and columns that are not whole 8-element fragments: the pass leaves F32 exact and refuses BF16.
    for extents in [[4, 12, 8], [4, 16, 12]] {
        let program = compiled_matmul(extents, DType::F32, MatmulPrecision::DEFAULT).unwrap();
        assert_eq!(
            contraction_of(&program),
            (OperandPrecision::Exact, AieMultiply::ScalarF32, (1, 1)),
            "{extents:?}"
        );
        assert_eq!(
            compile_refusal(compiled_matmul(
                extents,
                DType::BF16,
                MatmulPrecision::DEFAULT
            )),
            Capability::AieSchedule,
            "{extents:?}"
        );
    }
    // Non-multiple-of-4 rows (including M=1 vocab head) now plan on the matrix unit.
    for extents in [[1, 16, 8], [6, 16, 8]] {
        let program = compiled_matmul(extents, DType::BF16, MatmulPrecision::DEFAULT).unwrap();
        assert_eq!(
            contraction_of(&program),
            (narrow, fragments(FragmentOperand::Bf16), (1, 1)),
            "{extents:?}"
        );
    }
    assert_eq!(
        compile_refusal(compiled_matmul(
            [16, 64, 32],
            DType::BF16,
            MatmulPrecision::Exact
        )),
        Capability::DtypeLowering
    );
    // BF16 x BF16 -> BF16: refused under Exact (no scalar schedule), planned on the matrix unit under DEFAULT
    // (no scratch when k_steps == 1; F32 tile-local scratch + last body when K-streamed).
    let bf16 = matmul_graph(vec![16, 64], vec![64, 32], DType::BF16);
    assert_eq!(aie_refusal(&bf16), Capability::DtypeLowering);
    let target = Target::Npu(NpuTarget::Aie {
        target: AieTargetId::Xdna2,
        caps: xdna_like_caps(),
    });
    let bf16_opts = |policy| {
        poot_graph_plan::CompileOptions {
            npu: Some(npu_lowering()),
            ..poot_graph_plan::CompileOptions::new(poot_graph_plan::CompileLimits::STANDARD)
        }
        .with_matmul_precision(policy)
    };
    let single_bf16 =
        poot_graph_plan::compile(&bf16, &target, &bf16_opts(MatmulPrecision::DEFAULT)).unwrap();
    assert_eq!(
        contraction_of(&single_bf16),
        (
            narrow,
            AieMultiply::Bf16Fragments {
                a: FragmentOperand::Bf16,
                b: FragmentOperand::Bf16,
                out: FragmentOperand::Bf16,
            },
            (1, 1),
        )
    );
    let (single_recipe, single_progs) =
        super::region_link(&single_bf16, &single_bf16.regions()[0]).unwrap();
    assert!(single_recipe.tiles()[0].scratch.is_empty());
    assert!(single_progs[0].carried.is_none() && single_progs[0].last.is_none());

    let streamed_bf16_g = matmul_graph(vec![8, 2048], vec![2048, 64], DType::BF16);
    let streamed_bf16 = poot_graph_plan::compile(
        &streamed_bf16_g,
        &target,
        &bf16_opts(MatmulPrecision::DEFAULT),
    )
    .unwrap();
    let (streamed_recipe, streamed_progs) =
        super::region_link(&streamed_bf16, &streamed_bf16.regions()[0]).unwrap();
    assert_eq!(
        streamed_recipe.tiles()[0].scratch,
        vec![crate::AieScratch {
            elements: 8 * 64,
            element: poot_target::AieElement::F32,
        }]
    );
    assert!(streamed_progs[0].carried.is_some() && streamed_progs[0].last.is_some());
}

/// POOT-1666 SC-002: the tile-local `F32` scratch buffer of a K-streamed `BF16`-result contraction counts in
/// the tile-local byte budget before linking.
///
/// - On `[1, 16] x [16, 8]` `BF16` (`M = 1` and `N = 8` cannot be split further): `k_steps = 1` needs 608 B,
///   while `k_steps = 2` needs 320 B of FIFOs plus 32 B of `F32` scratch (352 B total). At a 352 B budget it
///   plans with `k_steps = 2` and no `carried` body (`first` + `last`); at a 336 B budget (which fits only
///   without scratch) planning refuses with `Capability::AieSchedule`.
/// - On real XDNA2's 64,512 B budget, `[960, 4096] x [4096, 8]` `BF16` fits on 1 tile ONLY without its
///   30,720 B `F32` scratch (61,696 B FIFOs <= 64,512 B; 92,416 B with scratch > 64,512 B), so `choose_tiling`
///   splits it across 2 tiles instead of emitting an oversized 1-tile recipe.
///
/// Mutation: drop tile-local scratch from `busiest_tile_bytes` and `search_invocation`; the 336 B shape plans
/// instead of returning `Capability::AieSchedule`, and the 960 x 4096 x 8 shape picks 1 tile (92,416 B > 64 KB).
#[test]
fn bf16_result_scratch_counts_in_the_tile_local_budget() {
    use poot_graph_ir::MatmulPrecision;
    use poot_kernelgen::{AieMultiply, ContractionTiling, FragmentOperand};

    let multiply = AieMultiply::Bf16Fragments {
        a: FragmentOperand::Bf16,
        b: FragmentOperand::Bf16,
        out: FragmentOperand::Bf16,
    };
    let g_tight = matmul_graph(vec![1, 16], vec![16, 8], DType::BF16);
    let compile_budget = |bytes: u32| {
        let mut caps = xdna_like_caps();
        caps.tile_local_bytes = Queried::Known(bytes);
        let target = Target::Npu(NpuTarget::Aie {
            target: AieTargetId::Xdna2,
            caps,
        });
        poot_graph_plan::compile(
            &g_tight,
            &target,
            &poot_graph_plan::CompileOptions {
                npu: Some(npu_lowering()),
                ..poot_graph_plan::CompileOptions::new(poot_graph_plan::CompileLimits::STANDARD)
            }
            .with_matmul_precision(MatmulPrecision::DEFAULT),
        )
    };
    // 352 B = 320 B FIFOs + 32 B F32 scratch: plans as 1 tile x 2 K steps (`first` + `last`, no `carried`).
    let ok = compile_budget(352).expect("352 B fits 320 B FIFOs + 32 B scratch");
    assert_eq!(contraction_of(&ok).2, (1, 2));
    let (recipe, progs) = super::region_link(&ok, &ok.regions()[0]).unwrap();
    assert_eq!(recipe.tile_local_bytes(), 352);
    assert!(progs[0].carried.is_none() && progs[0].last.is_some());

    // 336 B fits 320 B FIFOs ONLY without the 32 B scratch -> refused with `Capability::AieSchedule`.
    assert_eq!(
        compile_refusal(compile_budget(336)),
        Capability::AieSchedule
    );

    // On real XDNA2's 64,512 B budget, `[960, 4096] x [4096, 8]` fits 1 tile without scratch (61,696 B)
    // and overflows with scratch (92,416 B).
    let caps = xdna_like_caps();
    let one_tile = ContractionTiling::new(960, 4096, 8, 1, 512).unwrap();
    let abi = contraction_abi(one_tile, multiply).unwrap();
    let one_tile_recipe =
        contraction_recipe(one_tile, multiply, abi, [0, 1, 2], AieTargetId::Xdna2).unwrap();
    assert_eq!(one_tile_recipe.tile_local_bytes(), 92_416);
    assert_eq!(
        super::validate_region_recipe(&one_tile_recipe, &caps),
        Err(AieLimitRefusal::Exceeded {
            resource: "link recipe tile-local bytes",
            needed: 92_416,
            available: 64_512,
        })
    );
    let chosen = super::choose_tiling([1, 960, 4096, 8], multiply, AieTargetId::Xdna2, &caps)
        .expect("960x4096x8 splits across tiles");
    assert!(
        chosen.tiles() > 1 || chosen.invocations() > 1,
        "1-tile cut overflows with scratch, got {chosen:?}"
    );
}

/// POOT-1665: the matrix unit's tiling is chosen like the scalar one's, over its smaller BF16 weight, cutting
/// into whole fragments, and keeping every four-loop `B` transfer within the shim's repeats: `[4, 32768, 16]`
/// is one tile in 64 runs of four loops, and `[4, 65536, 16]`, whose one tile would need 128, is two tiles of
/// one column block, whose `B` takes three loops.
///
/// Mutation: drop the four-loop repeat bound in `validate_shim_transfer`: the third shape plans on one tile.
/// Mutation: drop the whole-fragment filter in `choose_tiling`: `[8, 2056, 64]` plans runs of `K` the unit
/// cannot cut, and generating them fails.
#[test]
fn the_matrix_units_tiling_stays_within_its_fragments_and_the_shims_repeats() {
    use poot_graph_ir::MatmulPrecision;
    let tiling = |extents| {
        let program = compiled_matmul(extents, DType::BF16, MatmulPrecision::DEFAULT).unwrap();
        contraction_of(&program).2
    };
    assert_eq!(tiling([4, 2048, 16]), (1, 4));
    assert_eq!(tiling([4, 32768, 16]), (1, 64));
    assert_eq!(tiling([4, 65536, 16]), (2, 128));
    // 2056 is 8 x 257: the only runs of `K` of whole fragments are all of it and 8. All of it fits no tile, and
    // 257 runs take four loops past the shim's repeats unless each tile has one column block, which takes 8
    // tiles. Runs of 514, which would fit sooner, cut fragments.
    assert_eq!(tiling([8, 2056, 64]), (8, 257));
}

/// POOT-1665 SC-002: the windows the shim fills the matrix unit's FIFOs with deliver each run in the blocks the
/// tile program reads, [`poot_kernelgen::FragmentBlocks`]: every element of every run's buffer is the element
/// of `A` or `B` the program's fragment there multiplies. `A` is three loops over blocks of 8 of `K`, running
/// on across the runs; `B` is four, the runs outermost, over blocks of 8 columns.
///
/// Mutation: give `A` the unblocked layout's rows when building operand windows (the scalar program's window
/// `[steps, m, run_k]` striding by the row stride `k`): the window pin fails, and so does the first element
/// that lands in another fragment. Mutation: stride `B`'s column blocks by the unblocked row stride `n`; the
/// recipe refuses the window as past its binding.
#[test]
fn the_matrix_units_windows_deliver_its_fragment_blocks() {
    use poot_kernelgen::{AieMultiply, ContractionTiling, FragmentOperand};
    let (m, k, n, tiles, steps) = (8usize, 64, 48, 3, 2);
    let tiling = ContractionTiling::new(m, k, n, tiles, steps).unwrap();
    let multiply = AieMultiply::Bf16Fragments {
        a: FragmentOperand::F32,
        b: FragmentOperand::Bf16,
        out: FragmentOperand::F32,
    };
    let abi = contraction_abi(tiling, multiply).unwrap();
    let recipe = contraction_recipe(tiling, multiply, abi, [0, 1, 2], AieTargetId::Xdna2).unwrap();
    let host = |fifo: usize| match recipe.fifos()[fifo].producer {
        FifoEnd::Host { binding, window } => (binding, window),
        FifoEnd::Tile { .. } => panic!("FIFO {fifo} is not the host's to fill"),
    };
    let shape = |window: crate::DmaWindow| (window.offset, window.sizes, window.strides);
    assert_eq!(shape(host(0).1), (0, [1, 8, 8, 8], [0, 8, 64, 1]));
    for tile in 0..tiles {
        assert_eq!(
            shape(host(1 + tile).1),
            (16 * tile as u64, [2, 2, 32, 8], [32 * 48, 8, 48, 1]),
            "tile {tile}"
        );
    }

    // The elements a window moves, in order: what the shim streams into the FIFO's buffers, one after the
    // other.
    let streamed = |window: crate::DmaWindow| -> Vec<usize> {
        let [s3, s2, s1, s0] = window.sizes;
        let [t3, t2, t1, t0] = window.strides;
        (0..s3)
            .flat_map(|a| (0..s2).map(move |b| (a, b)))
            .flat_map(|(a, b)| (0..s1).map(move |c| (a, b, c)))
            .flat_map(|(a, b, c)| (0..s0).map(move |d| (a, b, c, d)))
            .map(|(a, b, c, d)| (window.offset + a * t3 + b * t2 + c * t1 + d * t0) as usize)
            .collect()
    };
    let blocks = tiling.fragment_blocks().unwrap();
    let (run_k, tile_n) = (tiling.run_k(), tiling.tile_n());
    let a_runs = streamed(host(0).1);
    for tile in 0..tiles {
        let b_runs = streamed(host(1 + tile).1);
        for step in 0..steps {
            let a_run = &a_runs[step * m * run_k..][..m * run_k];
            let b_run = &b_runs[step * run_k * tile_n..][..run_k * tile_n];
            let k0 = step * run_k;
            for kb in 0..blocks.k_blocks {
                for mb in 0..blocks.full_row_blocks() {
                    for i in 0..32 {
                        let (row, column) = (mb * 4 + i / 8, k0 + kb * 8 + i % 8);
                        assert_eq!(
                            a_run[blocks.a_fragment(mb, kb) + i],
                            row * k + column,
                            "A run {step}, fragment ({mb}, {kb}), element {i}"
                        );
                    }
                }
                for nb in 0..blocks.column_blocks {
                    for i in 0..64 {
                        let (row, column) = (k0 + kb * 8 + i / 8, tile * tile_n + nb * 8 + i % 8);
                        assert_eq!(
                            b_run[blocks.b_fragment(kb, nb) + i],
                            row * n + column,
                            "B of tile {tile} run {step}, fragment ({kb}, {nb}), element {i}"
                        );
                    }
                }
            }
        }
    }
}

/// POOT-1665: the matrix unit's operands arrive in blocks only the shim lays out, so a matrix-unit contraction
/// is a region of its own even on one tile in one run: the equation that reads its result is a second
/// artifact.
///
/// Mutation: keep only `tiles > 1 || steps > 1` in the filter `aie_region_recipe` makes a contraction a region
/// of its own with: one region of two equations, whose recipe feeds the unit through a core's row-major FIFO.
#[test]
fn a_one_tile_matrix_unit_contraction_is_a_region_of_its_own() {
    let g = graph_of(|b| {
        let x = b.constant("a", TensorType::f32(vec![16, 64])).unwrap();
        let w = b
            .constant("b", TensorType::new(vec![64, 32], DType::BF16))
            .unwrap();
        let bias = b.constant("c", TensorType::f32(vec![16, 32])).unwrap();
        let product = b.matmul(x, w).unwrap();
        b.binary(poot_graph_ir::ElementwiseBinOp::Add, product, bias)
            .unwrap()
    });
    let target = Target::Npu(NpuTarget::Aie {
        target: AieTargetId::Xdna2,
        caps: xdna_like_caps(),
    });
    let program = poot_graph_plan::compile(
        &g,
        &target,
        &poot_graph_plan::CompileOptions {
            npu: Some(npu_lowering()),
            ..poot_graph_plan::CompileOptions::new(poot_graph_plan::CompileLimits::STANDARD)
        },
    )
    .unwrap();
    assert_eq!(program.regions().len(), 2, "{:?}", program.regions());
}

/// POOT-1283: a tiling with more runs than a FIFO can move buffers in one invocation has no recipe, and the
/// reason says that, not that the tile's bytes overflowed.
///
/// Mutation: report the run count as `AieAbiMismatch::TileLocalOverflow` in `contraction_fifos`.
#[test]
fn a_run_count_past_the_recipes_range_is_refused_by_name() {
    let steps = 1usize << 32;
    let tiling = poot_kernelgen::ContractionTiling::new(1, steps, 1, 1, steps).unwrap();
    let multiply = poot_kernelgen::AieMultiply::ScalarF32;
    let abi = contraction_abi(tiling, multiply).unwrap();
    assert_eq!(
        contraction_recipe(tiling, multiply, abi, [0, 1, 2], AieTargetId::Xdna2),
        Err(AieAbiRefusal::Recipe(AieAbiMismatch::RunCount {
            steps: 1 << 32
        }))
    );
}

/// POOT-1283: a run is bounded, because the driver cuts off one that goes on too long, so each tile is given
/// at most the target's work per run: `m x n' x (k + 2 steps)`.
///
/// - `[64, 2048] x [2048, 960]` fits the tile memory on 8 tiles, 31.5 million of work each; the first split
///   of `N` within 12 million is 12 tiles, 11.8 million each.
/// - `[4, 61440] x [61440, 720]` is within it by 0.2 percent on 15 tiles in 480 runs: the hardware row near the
///   bound.
/// - `[32, 2^18] x [2^18, 1]` is 8.5 million on one tile. Twice the `K` is 17 million, and one column cannot
///   be split: refused with both numbers.
/// - A target whose work per run nobody measured admits no contraction.
///
/// Mutation: drop the work check in `choose_tiling`; the first shape plans on 8 tiles and the second plans.
#[test]
fn a_contraction_longer_than_a_run_may_be_is_split_further_or_refused() {
    assert_eq!(planned_tiling([64, 2048, 960]), (12, 128));
    assert_eq!(planned_tiling([4, 61440, 720]), (15, 480));
    assert_eq!(planned_tiling([32, 1 << 18, 1]).0, 1);
    assert_eq!(
        matmul_refusal([1, 1 << 24, 1]),
        Capability::AieLimit(AieLimitRefusal::Exceeded {
            resource: "core work per run",
            needed: (1 << 24) + 2 * 8192,
            available: 12_000_000
        })
    );
    let mut unmeasured = xdna_like_caps();
    unmeasured.region.core_work_per_run = Queried::Unknown;
    let plain = matmul_graph(vec![2, 3], vec![3, 4], DType::F32);
    match plan_aie_with(&plain, unmeasured) {
        Err(PlanError::Refused(refusal)) => assert_eq!(
            refusal.missing,
            Capability::AieLimit(AieLimitRefusal::Unknown {
                limit: "core work per run"
            })
        ),
        other => panic!("expected a typed refusal, got {:?}", other.map(|_| ())),
    }
}

/// POOT-1283: what planning a contraction costs does not grow with its row count. `[2^40, 64] x [64, 15]`
/// fits no tile, and the planner says so without writing anything down per row: a planner that holds one
/// entry for each of the 2^40 rows an output window drains cannot answer at all.
///
/// Mutation: in `choose_tiling` build each candidate's recipe without asking its tile-local bytes first, and
/// have the recipe's overlap check list the runs of every drain; the test does not finish (run it under a
/// memory cap). Either one alone leaves it answering.
#[test]
fn a_contraction_of_any_number_of_rows_is_refused_without_listing_them() {
    assert_eq!(matmul_refusal([1 << 40, 8191, 15]), Capability::AieSchedule);
    assert!(matches!(
        matmul_refusal([1 << 40, 64, 15]),
        Capability::AieLimit(AieLimitRefusal::Exceeded {
            resource: "core work per run",
            ..
        })
    ));
}

/// The refusal the planner gives `[m, k] x [k, n]` on [`xdna_like_caps`].
fn matmul_refusal([m, k, n]: [usize; 3]) -> Capability {
    let g = matmul_graph(vec![m, k], vec![k, n], DType::F32);
    match plan_aie_with(&g, xdna_like_caps()) {
        Err(PlanError::Refused(refusal)) => refusal.missing,
        other => panic!(
            "[{m}, {k}] x [{k}, {n}]: expected a refusal, got {:?}",
            other.map(|planned| planned.choice.label())
        ),
    }
}

/// POOT-1283: a stride of 2^20 elements is the largest the shim DMA takes. `A` of `[2, k]` is read as a run
/// of `k'` columns of one row, then of the other, `k` elements away: `[2, 2^20] x [2^20, 1]` plans, and the
/// next `k` with a run of its own, 2^20 + 512, is refused although it fits the tile.
///
/// Mutation: drop the stride bound in `validate_shim_transfer`; the second shape plans.
#[test]
fn a_transfer_stride_past_the_shim_bound_is_refused() {
    let k = 1 << 20;
    assert_eq!(planned_tiling([2, k, 1]), (1, 2048));
    // Prime M = 5003 (> MAX_INVOCATIONS = 4096) cannot split M across invocations, so A's row stride stays k + 512 > 2^20.
    assert_eq!(matmul_refusal([5003, k + 512, 1]), Capability::AieSchedule);
}

/// POOT-1283: what has no AIE contraction schedule is refused by name, through the ordinary planner: a
/// non-trivial broadcast batch matmul, a narrow-float one, and any of them on an unmeasured part.
#[test]
fn a_contraction_with_no_aie_schedule_is_a_typed_refusal() {
    let broadcast_batched = matmul_graph(vec![2, 1, 3, 4], vec![1, 3, 4, 5], DType::F32);
    assert_eq!(aie_refusal(&broadcast_batched), Capability::AieSchedule);
    let bf16 = matmul_graph(vec![2, 3], vec![3, 4], DType::BF16);
    assert_eq!(aie_refusal(&bf16), Capability::DtypeLowering);
    let plain = matmul_graph(vec![2, 3], vec![3, 4], DType::F32);
    match plan_aie_with(&plain, unmeasured_caps()) {
        Err(PlanError::Refused(refusal)) => assert!(
            matches!(
                refusal.missing,
                Capability::AieLimit(AieLimitRefusal::Unknown { .. })
            ),
            "{:?}",
            refusal.missing
        ),
        other => panic!("expected a typed refusal, got {:?}", other.map(|_| ())),
    }
}

/// POOT-1283: the recipe a tiled, streamed contraction links with: `A` is one stream every tile reads, each
/// tile streams its own columns of `B` and drains its own columns of the result, one run at a time under a
/// held output; and every tile runs the first body once and the carried body for the later runs.
///
/// Mutation: drain one tile's columns fewer in `contraction_fifos` (loop the output FIFOs over
/// `0..tiles - 1`); the recipe refuses the wiring and `compile` reports `AieAbi(Recipe(..))`.
/// Mutation: drain every tile's columns at offset 0 there; the recipe refuses the overlap, and `compile`
/// reports it the same way.
#[test]
fn a_tiled_contraction_links_one_slice_of_n_per_tile() {
    let g = matmul_graph(vec![64, 64], vec![64, 512], DType::F32);
    let target = Target::Npu(NpuTarget::Aie {
        target: AieTargetId::Xdna2,
        caps: xdna_like_caps(),
    });
    let program = poot_graph_plan::compile(
        &g,
        &target,
        &poot_graph_plan::CompileOptions {
            npu: Some(npu_lowering()),
            ..poot_graph_plan::CompileOptions::new(poot_graph_plan::CompileLimits::STANDARD)
        }
        .with_matmul_precision(poot_graph_ir::MatmulPrecision::Exact),
    )
    .unwrap();
    let [region] = program.regions() else {
        panic!("one contraction is one region: {:?}", program.regions());
    };
    let (recipe, programs) = super::region_link(&program, region).unwrap();
    assert_eq!((recipe.tiles().len(), programs.len()), (8, 8));
    assert!(recipe.tiles().iter().all(|tile| tile.steps == 4));
    assert!(programs.iter().all(|program| program.carried.is_some()));
    // The host side, window by window: `A` in 4 runs of 16 of its 64 columns, tile `t`'s 64 columns of `B`
    // in 4 runs of 16 rows, and the same columns of the result.
    let window = |end: &FifoEnd| match *end {
        FifoEnd::Host { binding, window } => (binding, window.offset, window.sizes, window.strides),
        FifoEnd::Tile { .. } => panic!("a tile end where the host's was expected"),
    };
    assert_eq!(
        window(&recipe.fifos()[0].producer),
        (0, 0, [1, 4, 64, 16], [0, 16, 64, 1])
    );
    for tile in 0..8 {
        let columns = tile as u64 * 64;
        assert_eq!(
            window(&recipe.fifos()[1 + tile].producer),
            (1, columns, [1, 4, 16, 64], [0, 16 * 512, 512, 1])
        );
        assert_eq!(
            window(&recipe.fifos()[9 + tile].consumers[0]),
            (2, columns, [1, 1, 64, 64], [0, 0, 512, 1])
        );
    }
    // The shim streams: `A` once and a slice of `B` per tile in, a slice of the result per tile out.
    assert_eq!(recipe.host_streams(), (9, 8));
    for tile in 0..8 {
        assert_eq!(recipe.tile_streams(tile), (2, 1));
    }
    // 8 (64 x 16 + 16 x 64 + 64 x 64) bytes on each tile.
    assert_eq!(recipe.tile_local_bytes(), 8 * (1024 + 1024 + 4096));
}

/// The planner finalizes an AIE plan against the target's own limits: the shape ABI it derives from the
/// plan's choice lays its three bindings out in two host arenas (the reads, the write), an unmeasured
/// limit refuses (never a guess), and a measured one the ABI exceeds refuses with both numbers.
/// Mutation: drop `check_shape_abi_limits` from `finalize_aie`; both rows plan.
#[test]
fn the_planner_refuses_a_shape_abi_the_target_cannot_bind() {
    let add = add_graph(vec![2, 3], vec![2, 3], DType::F32);
    let refusal = |caps| match plan_aie_with(&add, caps) {
        Err(PlanError::Refused(refusal)) => refusal.missing,
        other => panic!("expected a typed refusal, got {:?}", other.map(|_| ())),
    };
    assert_eq!(
        refusal(unmeasured_caps()),
        Capability::AieLimit(AieLimitRefusal::Unknown {
            limit: "host buffers"
        })
    );
    let one = AieCaps {
        host_bindings: Queried::Known(1),
        ..aie_caps()
    };
    assert_eq!(
        refusal(one),
        Capability::AieLimit(AieLimitRefusal::Exceeded {
            resource: "host buffers",
            needed: 2,
            available: 1
        })
    );
    assert!(plan_aie(&add).is_ok(), "control: the roomy target plans it");
}

/// Finalization of the linked artifact reads the target's limits: an unmeasured limit refuses (never
/// a guess), and a reservation past a measured one refuses with both numbers. Mutation: treat
/// `Unknown` as unbounded, or drop the `needed > available` comparison.
#[test]
fn a_linked_artifact_is_refused_against_unknown_and_exceeded_target_limits() {
    let add = add_graph(vec![2, 3], vec![2, 3], DType::F32);
    let planned = plan_aie(&add).unwrap();
    let body = planned.plan().single().unwrap().body().clone();
    let abi = aie_shape_abi(&planned.choice).unwrap();
    let dir = scratch("limits");
    let compiled = compile_aie(
        &[(&body).into()],
        &single_tile_recipe(AieTargetId::Xdna2, &abi),
        &scripted_toolchain(&dir, true),
        &KernelCache::at(dir.join("cache"), CodegenTarget::AieCore),
        NonZeroU64::new(1 << 20).unwrap(),
    )
    .unwrap();
    let artifact = &compiled.artifact;
    assert_eq!(validate_linked_artifact(artifact, &aie_caps()), Ok(()));
    let unmeasured = unmeasured_caps();
    assert_eq!(
        validate_linked_artifact(artifact, &unmeasured),
        Err(AieLimitRefusal::Unknown {
            limit: "tile-local bytes"
        })
    );
    // Three FIFOs of 6 words at depth 2.
    let tiny = AieCaps {
        tile_local_bytes: Queried::Known(143),
        ..aie_caps()
    };
    assert_eq!(
        validate_linked_artifact(artifact, &tiny),
        Err(AieLimitRefusal::Exceeded {
            resource: "tile-local bytes",
            needed: 144,
            available: 143
        })
    );
    let one_buffer = AieCaps {
        host_bindings: Queried::Known(1),
        ..aie_caps()
    };
    assert_eq!(
        validate_linked_artifact(artifact, &one_buffer),
        Err(AieLimitRefusal::Exceeded {
            resource: "host buffers",
            needed: 2,
            available: 1
        })
    );
    let no_room = AieCaps {
        instruction_bytes: Queried::Known(3),
        ..aie_caps()
    };
    assert_eq!(
        validate_linked_artifact(artifact, &no_room),
        Err(AieLimitRefusal::Exceeded {
            resource: "instruction bytes",
            needed: 4,
            available: 3
        })
    );
}

/// A planned AIE kernel without the IRON driver fails the ordinary compile with the named stage and no
/// entry: the planner admitted the plan, the toolchain boundary is the compiler's.
#[test]
fn a_planned_aie_kernel_without_the_iron_driver_is_a_typed_compile_error() {
    let add = add_graph(vec![2, 3], vec![2, 3], DType::F32);
    let planned = plan_aie(&add).unwrap();
    let body = planned.plan().single().unwrap().body().clone();
    let abi = aie_shape_abi(&planned.choice).unwrap();
    let dir = scratch("no-iron");
    let cache = KernelCache::at(dir.join("cache"), CodegenTarget::AieCore);
    let error = compile_aie(
        &[(&body).into()],
        &single_tile_recipe(AieTargetId::Xdna2, &abi),
        &scripted_toolchain(&dir, false),
        &cache,
        NonZeroU64::new(1 << 20).unwrap(),
    )
    .map(|_| ())
    .unwrap_err();
    assert!(
        matches!(
            error,
            AieCompileError::ToolchainMissing {
                stage: crate::AieStage::Iron,
                ..
            }
        ),
        "got {error:?}"
    );
    let dir = cache
        .dir()
        .expect("the cache sits at an explicit directory");
    assert!(!dir.exists() || std::fs::read_dir(dir).unwrap().next().is_none());
}

/// An AIE core binds each tensor as a flat word buffer of at least one element; a zero-element tensor has
/// no such buffer, and the shape ABI the planner derives refuses it, naming the binding.
///
/// Mutation: make the `dims.contains(&0)` check in `AieShapeAbi::new` never fire; the empty add plans for
/// the core and this row goes red (the `AieAbi` match fails).
#[test]
fn a_zero_element_tensor_on_an_aie_core_is_an_aie_abi_refusal() {
    let add = |rows: usize| add_graph(vec![rows, 4], vec![rows, 4], DType::F32);
    plan_aie(&add(2)).expect("a non-empty add plans for the core");
    let Err(PlanError::Refused(refusal)) = plan_aie(&add(0)) else {
        panic!("a zero-element add must be refused");
    };
    assert!(matches!(
        refusal.missing,
        Capability::AieAbi(AieAbiRefusal::Abi(AieArtifactError::ZeroDimension {
            index: 0
        }))
    ));
}

fn compile_aie_program(g: &Graph, caps: AieCaps) -> poot_graph_plan::Program {
    let target = Target::Npu(NpuTarget::Aie {
        target: AieTargetId::Xdna2,
        caps,
    });
    poot_graph_plan::compile(
        g,
        &target,
        &poot_graph_plan::CompileOptions {
            npu: Some(npu_lowering()),
            ..poot_graph_plan::CompileOptions::new(poot_graph_plan::CompileLimits::STANDARD)
        },
    )
    .unwrap()
}

/// POOT-1730: a broadcast binary whose operand exceeds tile memory cuts into runs repeating the broadcast
/// operand via the shim's outer `stride == 0` repeat loop; more than 64 repeats split across tiles so each
/// tile stays within the 64-repeat limit; a small broadcast operand that fits in one tile is held across all
/// runs instead of re-streamed.
#[test]
fn oversized_broadcast_binaries_cut_with_outer_repeat_or_held_operand() {
    let window = |end: &FifoEnd| match *end {
        FifoEnd::Host { binding, window } => (binding, window.offset, window.sizes, window.strides),
        FifoEnd::Tile { .. } => panic!("expected host FIFO end"),
    };

    // Causal mask shape: `[1, 14, 64, 256] + [1, 1, 64, 256]` (mask is 65536 B > 64512 B).
    let mask_add = add_graph(vec![1, 14, 64, 256], vec![1, 1, 64, 256], DType::F32);
    let program = compile_aie_program(&mask_add, xdna_like_caps());
    let [region] = program.regions() else {
        panic!("one region expected");
    };
    let (recipe, programs) = super::region_link(&program, region).unwrap();
    assert_eq!(recipe.tiles().len(), 1);
    assert_eq!(programs.len(), 1);
    assert!(programs[0].carried.is_none());
    assert!(recipe.tiles()[0].steps > 1);
    assert!(recipe.tile_local_bytes() <= 64_512);
    // The broadcast operand (binding 1) repeats 14 times via outer `stride == 0`.
    assert_eq!(
        window(&recipe.fifos()[1].producer),
        (1, 0, [14, 1, 1, 16384], [0, 0, 0, 1])
    );

    // More than 64 repeats: `[1, 128, 16, 256] + [1, 1, 16, 256]` splits across 2 tiles of 64 repeats each,
    // sharing one broadcast FIFO across both tiles.
    let big_repeat = add_graph(vec![1, 128, 16, 256], vec![1, 1, 16, 256], DType::F32);
    let program = compile_aie_program(&big_repeat, xdna_like_caps());
    let [region] = program.regions() else {
        panic!("one region expected");
    };
    let (recipe, _) = super::region_link(&program, region).unwrap();
    assert_eq!(recipe.tiles().len(), 2);
    assert_eq!(
        window(&recipe.fifos()[2].producer),
        (1, 0, [64, 1, 1, 4096], [0, 0, 0, 1])
    );
    assert_eq!(recipe.fifos()[2].consumers.len(), 2);

    // Held small broadcast operand: `Ge [1, 1, 64, 1] >= [1, 1, 1, 256]` holds the 256-element RHS in one
    // depth-1 FIFO across all runs.
    let ge = graph_of(|b| {
        let x = b.constant("a", TensorType::f32(vec![1, 1, 64, 1])).unwrap();
        let y = b
            .constant("b", TensorType::f32(vec![1, 1, 1, 256]))
            .unwrap();
        b.binary(poot_graph_ir::ElementwiseBinOp::Ge, x, y).unwrap()
    });
    let program = compile_aie_program(&ge, xdna_like_caps());
    let [region] = program.regions() else {
        panic!("one region expected");
    };
    let (recipe, _) = super::region_link(&program, region).unwrap();
    assert_eq!(recipe.tiles().len(), 1);
    assert!(recipe.tiles()[0].steps > 1);
    assert_eq!(recipe.fifos()[1].per_run, 1);
    assert_eq!(
        window(&recipe.fifos()[1].producer),
        (1, 0, [1, 1, 1, 256], [0, 0, 0, 1])
    );
}

/// POOT-1730: gather whose table exceeds tile memory cuts along the inner table dimension in runs (holding
/// the index), or tiles the inner dimension across tiles and steps over indices when both exceed a tile.
#[test]
fn oversized_gather_cuts_along_inner_and_index_dimensions() {
    let gather_graph = |table: Vec<usize>, indices: Vec<usize>| {
        graph_of(|b| {
            let t = b.constant("t", TensorType::f32(table)).unwrap();
            let i = b
                .constant("i", TensorType::new(indices, DType::I32))
                .unwrap();
            b.gather(t, 0, i).unwrap()
        })
    };

    // `[256, 64]` (65536 B) by `[1, 64]`: 1 tile, inner cut in 4 steps, held index FIFO.
    let g1 = gather_graph(vec![256, 64], vec![1, 64]);
    let p1 = compile_aie_program(&g1, xdna_like_caps());
    let [r1] = p1.regions() else {
        panic!("one region expected");
    };
    let (recipe1, _) = super::region_link(&p1, r1).unwrap();
    assert_eq!(recipe1.tiles().len(), 1);
    assert_eq!(recipe1.tiles()[0].steps, 4);
    assert_eq!(recipe1.fifos()[1].per_run, 1);
    assert!(recipe1.tile_local_bytes() <= 64_512);

    // `[1024, 16]` (131072 B) by `[1, 8192]` (65536 B): neither table nor index fits whole in a tile, so
    // it tiles the inner dimension across tiles and steps over indices (`InnerTilesIndexSteps`).
    let g2 = gather_graph(vec![1024, 16], vec![1, 8192]);
    let p2 = compile_aie_program(&g2, xdna_like_caps());
    let [r2] = p2.regions() else {
        panic!("one region expected");
    };
    let (recipe2, _) = super::region_link(&p2, r2).unwrap();
    assert!(recipe2.tiles().len() > 1);
    assert!(recipe2.tiles()[0].steps > 1);
    assert!(recipe2.tile_local_bytes() <= 64_512);
}

/// POOT-1730: equations that fit whole in a tile stay uncut and chain in one region; oversized equations cut
/// into runs and form separate regions so their streamed FIFOs never collide with another equation's body.
#[test]
fn uncut_equations_still_chain_while_cut_equations_isolate_into_regions() {
    let chain = |shape: Vec<usize>| {
        graph_of(|b| {
            let x = b.constant("x", TensorType::f32(shape.clone())).unwrap();
            let y = b.constant("y", TensorType::f32(shape.clone())).unwrap();
            let z = b.constant("z", TensorType::f32(shape)).unwrap();
            let sum = b
                .binary(poot_graph_ir::ElementwiseBinOp::Add, x, y)
                .unwrap();
            b.binary(poot_graph_ir::ElementwiseBinOp::Mul, sum, z)
                .unwrap()
        })
    };

    let small = compile_aie_program(&chain(vec![1, 4, 64]), xdna_like_caps());
    assert_eq!(small.regions().len(), 1, "small equations chain on-chip");

    let big = compile_aie_program(&chain(vec![1, 64, 896]), xdna_like_caps());
    assert_eq!(
        big.regions().len(),
        2,
        "cut equations each form their own region"
    );
    for region in big.regions() {
        let (recipe, _) = super::region_link(&big, region).unwrap();
        assert!(recipe.tile_local_bytes() <= 64_512);
    }
}

/// POOT-1730: a self-binary `x + x` over an oversized tensor shares one host read binding across both input
/// FIFOs in the run recipe.
#[test]
fn oversized_self_binary_links_both_operands_from_one_host_binding() {
    let g = graph_of(|b| {
        let x = b.constant("x", TensorType::f32(vec![1, 64, 896])).unwrap();
        b.binary(poot_graph_ir::ElementwiseBinOp::Add, x, x)
            .unwrap()
    });
    let program = compile_aie_program(&g, xdna_like_caps());
    let [region] = program.regions() else {
        panic!("one region expected");
    };
    let (recipe, _) = super::region_link(&program, region).unwrap();
    assert_eq!(recipe.abi().bindings().len(), 2);
    assert_eq!(recipe.fifos().len(), 3);
    assert!(matches!(
        recipe.fifos()[0].producer,
        FifoEnd::Host { binding: 0, .. }
    ));
    assert!(matches!(
        recipe.fifos()[1].producer,
        FifoEnd::Host { binding: 0, .. }
    ));
    assert!(matches!(
        recipe.fifos()[2].consumers[0],
        FifoEnd::Host { binding: 1, .. }
    ));
}

/// POOT-1730: `validate_shim_transfer` enforces the measured XDNA2 outer-repeat (`stride == 0`) boundaries:
/// up to 64 repeats on the outermost loop are allowed (and 65 refused); strided inner loops past `D1 = 1023`
/// are refused while `D2` past 1023 is allowed.
#[test]
fn validate_shim_transfer_enforces_outer_repeat_and_inner_loop_bounds() {
    let caps = xdna_like_caps();
    let check = |sizes: [u64; 4], strides: [u64; 4]| {
        super::validate_shim_transfer(
            crate::DmaWindow {
                offset: 0,
                sizes,
                strides,
            },
            &caps,
        )
    };
    // Contiguous outer repeat: 64 ok, 65 refused.
    assert!(check([64, 1, 1, 16384], [0, 0, 0, 1]).is_ok());
    assert!(check([65, 1, 1, 16384], [0, 0, 0, 1]).is_err());
    // Strided outer repeat: inner D1 <= 1023 ok, 1024 refused; outer inner-dim D2 > 1023 ok.
    assert!(check([4, 1, 1023, 16], [0, 0, 32, 1]).is_ok());
    assert!(check([4, 1, 1024, 16], [0, 0, 32, 1]).is_err());
    assert!(check([4, 2000, 2, 16], [0, 64, 32, 1]).is_ok());
}

/// POOT-1724: reshape aliases with zero dispatch, and oversized broadcast, slice (including odd-offset BF16),
/// transpose (F32 activations and BF16 weights up to `[151936, 896]`), and concat (2-way core and 3-way
/// disjoint-drain) all build valid XDNA2 link recipes within every hardware limit.
#[test]
fn aie_movement_ops_plan_and_tile_within_xdna2_limits() {
    use poot_graph_plan::{AieSchedule, Plan};
    use poot_kernelgen::{AieRunTiling, ConcatCut, SliceCut};

    let caps = xdna_like_caps();

    // Reshape -> Plan::Alias (F32 and scalar I32).
    let reshape_g = graph_of(|b| {
        let x = b
            .constant("x", TensorType::new(vec![1, 1], DType::I32))
            .unwrap();
        b.reshape(x, vec![]).unwrap()
    });
    let planned = plan_aie_with(&reshape_g, caps).unwrap();
    assert!(matches!(planned.plan(), Plan::Alias(_)));

    // Broadcast `[1, 2, 1, 256, 64] -> [1, 2, 7, 256, 64]` -> Prefix tiling with outer stride-0 repeat.
    let bcast_g = graph_of(|b| {
        let x = b
            .constant("x", TensorType::f32(vec![1, 2, 1, 256, 64]))
            .unwrap();
        b.broadcast(x, vec![1, 2, 7, 256, 64]).unwrap()
    });
    let prog = compile_aie_program(&bcast_g, caps);
    let [region] = prog.regions() else {
        panic!("one region expected");
    };
    let (recipe, _) = super::region_link(&prog, region).unwrap();
    super::validate_region_recipe(&recipe, &caps).unwrap();
    assert!(matches!(
        prog.kernel_choice(last_eqn(prog.graph())),
        KernelChoice::Serialized {
            schedule: AieSchedule::Run(run),
            ..
        } if matches!(run.tiling, AieRunTiling::Prefix { .. })
    ));

    // Odd-offset BF16 slice `[512, 64] -> [512, 16]` at start=3 -> SliceCut::AlignedOuter.
    let slice_g = graph_of(|b| {
        let x = b
            .constant("x", TensorType::new(vec![512, 64], DType::BF16))
            .unwrap();
        b.slice(x, 1, 3, 19).unwrap()
    });
    let prog = compile_aie_program(&slice_g, caps);
    let [region] = prog.regions() else {
        panic!("one region expected");
    };
    let (recipe, _) = super::region_link(&prog, region).unwrap();
    super::validate_region_recipe(&recipe, &caps).unwrap();
    assert!(matches!(
        prog.kernel_choice(last_eqn(prog.graph())),
        KernelChoice::Serialized {
            schedule: AieSchedule::Run(run),
            ..
        } if matches!(run.tiling, AieRunTiling::Slice { cut: SliceCut::AlignedOuter { .. }, .. })
    ));

    // Vocab BF16 transpose `[151936, 896] -> [896, 151936]` -> Transpose2d within XDNA2 limits.
    let tx_g = graph_of(|b| {
        let w = b
            .constant("w", TensorType::new(vec![151_936, 896], DType::BF16))
            .unwrap();
        b.transpose(w, vec![1, 0]).unwrap()
    });
    let prog = compile_aie_program(&tx_g, caps);
    let [region] = prog.regions() else {
        panic!("one region expected");
    };
    let (recipe, _) = super::region_link(&prog, region).unwrap();
    super::validate_region_recipe(&recipe, &caps).unwrap();
    assert!(matches!(
        prog.kernel_choice(last_eqn(prog.graph())),
        KernelChoice::Serialized {
            schedule: AieSchedule::Run(run),
            ..
        } if matches!(run.tiling, AieRunTiling::Transpose2d { .. })
    ));

    // 3-way concat (exceeds tile_input_channels = 2) -> ConcatCut::DisjointDrain.
    let concat_g = graph_of(|b| {
        let a = b.constant("a", TensorType::f32(vec![8, 16])).unwrap();
        let c = b.constant("b", TensorType::f32(vec![8, 32])).unwrap();
        let d = b.constant("c", TensorType::f32(vec![8, 16])).unwrap();
        b.concat(1, &[a, c, d]).unwrap()
    });
    let prog = compile_aie_program(&concat_g, caps);
    let [region] = prog.regions() else {
        panic!("one region expected");
    };
    let (recipe, _) = super::region_link(&prog, region).unwrap();
    super::validate_region_recipe(&recipe, &caps).unwrap();
    assert!(matches!(
        prog.kernel_choice(last_eqn(prog.graph())),
        KernelChoice::Serialized {
            schedule: AieSchedule::Run(run),
            ..
        } if matches!(run.tiling, AieRunTiling::Concat { cut: ConcatCut::DisjointDrain { .. }, .. })
    ));
}

/// POOT-1724: BF16 embedding gather `BF16[151936, 896]` by `I32[1, 64]` cuts via `GatherCut::Axis` with a
/// 1-word `I32` tile-local scratch cursor (`AieScratch`), serialized in canonical text and validated by
/// `check_tile` (refusing missing or read-only scratch).
#[test]
fn aie_bf16_embedding_gather_uses_axis_cut_with_tile_scratch() {
    use poot_graph_plan::AieSchedule;
    use poot_kernelgen::{AieRunTiling, GatherCut};
    use poot_target::{ArgAccess, ElementKind};

    let caps = xdna_like_caps();
    let g = graph_of(|b| {
        let table = b
            .constant("embed", TensorType::new(vec![151_936, 896], DType::BF16))
            .unwrap();
        let ids = b
            .constant("ids", TensorType::new(vec![1, 64], DType::I32))
            .unwrap();
        b.gather(table, 0, ids).unwrap()
    });
    let prog = compile_aie_program(&g, caps);
    let [region] = prog.regions() else {
        panic!("one region expected");
    };
    let (recipe, programs) = super::region_link(&prog, region).unwrap();
    super::validate_region_recipe(&recipe, &caps).unwrap();
    assert!(matches!(
        prog.kernel_choice(last_eqn(prog.graph())),
        KernelChoice::Serialized {
            schedule: AieSchedule::Run(run),
            ..
        } if matches!(run.tiling, AieRunTiling::Gather { cut: GatherCut::Axis { .. }, .. })
    ));
    assert!(recipe.canonical().contains(";scratch=1:I32"));
    assert_eq!(programs.len(), recipe.tiles().len());
    for (tile_idx, program) in programs.iter().enumerate() {
        assert!(
            program.carried.is_some(),
            "GatherCut::Axis must provide a carried body"
        );
        for body in [program.body, program.carried.unwrap()] {
            let args: Vec<_> = poot_codegen::try_arg_schema(body)
                .unwrap()
                .iter()
                .map(|a| (a.element(), a.access()))
                .collect();
            recipe.check_tile(tile_idx, body.has_trap(), &args).unwrap();
        }
    }
    // Check that `check_tile` refuses a body that omits the scratch parameter or binds it read-only.
    let bad_missing = vec![
        (ElementKind::Bf16, ArgAccess::Read),
        (ElementKind::I32, ArgAccess::Read),
        (ElementKind::Bf16, ArgAccess::Write),
    ];
    assert!(recipe.check_tile(0, false, &bad_missing).is_err());
    let bad_readonly = vec![
        (ElementKind::Bf16, ArgAccess::Read),
        (ElementKind::I32, ArgAccess::Read),
        (ElementKind::Bf16, ArgAccess::Write),
        (ElementKind::I32, ArgAccess::Read),
    ];
    assert!(recipe.check_tile(0, false, &bad_readonly).is_err());
}

/// POOT-1724: runtime-index `DynamicUpdateSlice` into F32 and BF16 KV state `[1, 2, 256, 64]` uses a 3-tile
/// pipeline (`mask`, `place`, `merge`) per group so every tile respects `tile_input_channels = 2` while
/// broadcasting the runtime `I32` index on-chip and keeping intermediate FIFOs off host memory.
#[test]
fn aie_runtime_dynamic_update_slice_uses_three_tile_pipeline_within_two_input_channels() {
    use poot_graph_plan::AieSchedule;
    use poot_kernelgen::AieRunTiling;

    let caps = xdna_like_caps();
    for kv_dtype in [DType::F32, DType::BF16] {
        let g = graph_of(|b| {
            let base = b
                .constant("kv", TensorType::new(vec![1, 2, 256, 64], kv_dtype))
                .unwrap();
            let upd = b
                .constant("upd", TensorType::f32(vec![1, 2, 64, 64]))
                .unwrap();
            let pos = b
                .constant("pos", TensorType::new(vec![], DType::I32))
                .unwrap();
            b.dynamic_update_slice_dyn(base, upd, pos, 2).unwrap()
        });
        let prog = compile_aie_program(&g, caps);
        let [region] = prog.regions() else {
            panic!("one region expected for {kv_dtype:?}");
        };
        let (recipe, programs) = super::region_link(&prog, region).unwrap();
        super::validate_region_recipe(&recipe, &caps).unwrap();
        assert!(matches!(
            prog.kernel_choice(last_eqn(prog.graph())),
            KernelChoice::Serialized {
                schedule: AieSchedule::Run(run),
                ..
            } if matches!(
                run.tiling,
                AieRunTiling::UpdateSlice {
                    runtime_index: true,
                    ..
                }
            )
        ));
        assert!(recipe.tiles().len().is_multiple_of(3));
        for (tile_idx, program) in programs.iter().enumerate() {
            let (reads, writes) = recipe.tile_streams(tile_idx);
            assert!(reads <= 2 && writes <= 2);
            let args: Vec<_> = poot_codegen::try_arg_schema(program.body)
                .unwrap()
                .iter()
                .map(|a| (a.element(), a.access()))
                .collect();
            recipe
                .check_tile(tile_idx, program.body.has_trap(), &args)
                .unwrap();
        }
    }
}

/// POOT-1724: `MatMul(x, Transpose([1, 0], w))` over a BF16 checkpoint weight folds into `DenseContraction`
/// on AIE (eliminating `Transpose` with zero per-step copy) and reads `[N, K]` with a 3-loop shim transfer.
#[test]
fn aie_dense_contraction_folds_transposed_bf16_weight_with_three_loop_dma() {
    use poot_graph_ir::{MatmulPrecision, OpKind};
    use poot_graph_plan::{AieSchedule, CompileLimits, CompileOptions, compile};

    let caps = xdna_like_caps();
    let g = graph_of(|b| {
        let x = b.constant("x", TensorType::f32(vec![16, 128])).unwrap();
        let w = b
            .constant("w", TensorType::new(vec![64, 128], DType::BF16))
            .unwrap();
        let wt = b.transpose(w, vec![1, 0]).unwrap();
        b.matmul(x, wt).unwrap()
    });
    for precision in [MatmulPrecision::Narrow, MatmulPrecision::Exact] {
        let prog = compile(
            &g,
            &Target::Npu(NpuTarget::Aie {
                target: AieTargetId::Xdna2,
                caps,
            }),
            &CompileOptions {
                npu: Some(crate::npu_lowering()),
                matmul_precision: precision,
                ..CompileOptions::new(CompileLimits::STANDARD)
            },
        )
        .unwrap();
        assert!(
            !prog
                .graph()
                .eqns()
                .iter()
                .any(|e| matches!(e.op, OpKind::Transpose { .. })),
            "{precision:?}: Transpose must be folded away"
        );
        let [region] = prog.regions() else {
            panic!("one region expected");
        };
        let (recipe, _) = super::region_link(&prog, region).unwrap();
        super::validate_region_recipe(&recipe, &caps).unwrap();
        let dc = prog
            .graph()
            .eqns()
            .iter()
            .find(|e| matches!(e.op, OpKind::DenseContraction { .. }))
            .unwrap();
        let KernelChoice::Serialized {
            schedule: AieSchedule::Contraction(c),
            ..
        } = prog.kernel_choice(dc)
        else {
            panic!("expected contraction schedule");
        };
        assert!(c.multiply.b_transposed());
        // Weight binding is `[64, 128]` (checkpoint `[N, K]`, not transposed `[128, 64]`).
        assert_eq!(recipe.abi().bindings()[1].dims(), &[64, 128]);
        // Every shim window on the weight binding has at most 3 loops.
        for window in recipe.host_windows() {
            assert!(window.loops().count() <= 3);
        }
    }
}

/// POOT-1726: greedy `SampleToken` plans uncut when it fits one tile, row-cut when multiple rows exceed
/// tile SRAM while one row fits, and vocab-streamed with a 5-word `I32` scratch state across Qwen2.5-0.5B
/// vocabulary size `151_936`; stochastic rules stay refused with `Capability::GpuOnly` and zero-element
/// logits are refused by the AIE ABI.
#[test]
fn aie_greedy_pick_plans_whole_row_cut_and_vocab_stream_with_scratch() {
    use poot_graph_ir::SampleRule;
    use poot_graph_plan::AieSchedule;
    use poot_kernelgen::{AieRunTiling, ErrorBound, GreedyPickCut};
    use poot_target::{ArgAccess, ElementKind};

    let caps = xdna_like_caps();

    // 1. Small `[3, 1000] -> [3, 2]` stays uncut (`AieSchedule::Whole`).
    let small = graph_of(|b| {
        let logits = b
            .constant("logits", TensorType::f32(vec![3, 1000]))
            .unwrap();
        b.sample_token(SampleRule::Greedy, logits, None, None, None)
            .unwrap()
    });
    let prog = compile_aie_program(&small, caps);
    let [region] = prog.regions() else {
        panic!("one region expected for small greedy pick");
    };
    let (recipe, programs) = super::region_link(&prog, region).unwrap();
    super::validate_region_recipe(&recipe, &caps).unwrap();
    assert!(matches!(
        prog.kernel_choice(last_eqn(prog.graph())),
        KernelChoice::Serialized {
            schedule: AieSchedule::Whole,
            contract,
            ..
        } if contract.bound == ErrorBound::Exact
    ));
    assert_eq!(programs.len(), 1);
    assert!(programs[0].carried.is_none());

    // 2. Multi-row `[4, 5000] -> [4, 2]` cuts across rows (`GreedyPickCut::Rows`).
    let row_cut = graph_of(|b| {
        let logits = b
            .constant("logits", TensorType::f32(vec![4, 5000]))
            .unwrap();
        b.sample_token(SampleRule::Greedy, logits, None, None, None)
            .unwrap()
    });
    let prog = compile_aie_program(&row_cut, caps);
    let [region] = prog.regions() else {
        panic!("one region expected for row-cut greedy pick");
    };
    let (recipe, programs) = super::region_link(&prog, region).unwrap();
    super::validate_region_recipe(&recipe, &caps).unwrap();
    assert!(matches!(
        prog.kernel_choice(last_eqn(prog.graph())),
        KernelChoice::Serialized {
            schedule: AieSchedule::Run(run),
            ..
        } if matches!(
            run.tiling,
            AieRunTiling::GreedyPick {
                cut: GreedyPickCut::Rows { .. },
                ..
            }
        )
    ));
    for (tile_idx, program) in programs.iter().enumerate() {
        assert!(program.carried.is_none());
        let args: Vec<_> = poot_codegen::try_arg_schema(program.body)
            .unwrap()
            .iter()
            .map(|a| (a.element(), a.access()))
            .collect();
        recipe
            .check_tile(tile_idx, program.body.has_trap(), &args)
            .unwrap();
    }

    // 3. Qwen2.5-0.5B `[1, 1, 151_936] -> [1, 1, 2]` and `[4, 151_936] -> [4, 2]` stream along vocab
    //    with a 5-word `I32` tile-local scratch state and first/carried bodies.
    for shape in [vec![1, 1, 151_936], vec![4, 151_936]] {
        let vocab_g = graph_of(|b| {
            let logits = b
                .constant("logits", TensorType::f32(shape.clone()))
                .unwrap();
            b.sample_token(SampleRule::Greedy, logits, None, None, None)
                .unwrap()
        });
        let prog = compile_aie_program(&vocab_g, caps);
        let [region] = prog.regions() else {
            panic!("one region expected for {shape:?}");
        };
        let (recipe, programs) = super::region_link(&prog, region).unwrap();
        super::validate_region_recipe(&recipe, &caps).unwrap();
        assert!(matches!(
            prog.kernel_choice(last_eqn(prog.graph())),
            KernelChoice::Serialized {
                schedule: AieSchedule::Run(run),
                ..
            } if matches!(
                run.tiling,
                AieRunTiling::GreedyPick {
                    cut: GreedyPickCut::Vocab { chunk_v: 4748 },
                    ..
                }
            )
        ));
        assert!(recipe.canonical().contains(";scratch=5:I32"));
        assert_eq!(programs.len(), recipe.tiles().len());
        for (tile_idx, program) in programs.iter().enumerate() {
            let carried = program
                .carried
                .expect("GreedyPickCut::Vocab must provide a carried body");
            for body in [program.body, carried] {
                let args: Vec<_> = poot_codegen::try_arg_schema(body)
                    .unwrap()
                    .iter()
                    .map(|a| (a.element(), a.access()))
                    .collect();
                recipe.check_tile(tile_idx, body.has_trap(), &args).unwrap();
            }
        }
        // check_tile refuses a body missing the scratch buffer.
        let bad = vec![
            (ElementKind::F32, ArgAccess::Read),
            (ElementKind::I32, ArgAccess::Write),
        ];
        assert!(recipe.check_tile(0, false, &bad).is_err());
    }

    // 4. Non-greedy rules remain refused with Capability::GpuOnly.
    for rule in [
        SampleRule::Gumbel,
        SampleRule::GumbelTopK,
        SampleRule::GumbelTopKTopP,
    ] {
        let g = graph_of(|b| {
            let logits = b.constant("logits", TensorType::f32(vec![2, 16])).unwrap();
            let noise = b.constant("noise", TensorType::f32(vec![2, 16])).unwrap();
            let params_cols = if rule == SampleRule::GumbelTopKTopP {
                4
            } else {
                3
            };
            let params = b
                .constant("params", TensorType::f32(vec![2, params_cols]))
                .unwrap();
            let top_k = if rule == SampleRule::Gumbel {
                None
            } else {
                Some(
                    b.constant("top_k", TensorType::new(vec![2], DType::I32))
                        .unwrap(),
                )
            };
            b.sample_token(rule, logits, Some(noise), Some(params), top_k)
                .unwrap()
        });
        assert_eq!(aie_refusal(&g), Capability::GpuOnly, "{rule:?}");
    }

    // 5. Zero-element logits are refused by the AIE ABI.
    let empty = graph_of(|b| {
        let logits = b.constant("logits", TensorType::f32(vec![1, 0])).unwrap();
        b.sample_token(SampleRule::Greedy, logits, None, None, None)
            .unwrap()
    });
    assert!(
        matches!(aie_refusal(&empty), Capability::AieAbi(_)),
        "expected AieAbi refusal for empty vocab"
    );
}

/// POOT-1282: `ScatterUpdate` lowers to a 3-tile pipeline (`mask`, `place`, `merge`) per group on AIE
/// across `F32`, `BF16`, and `I32` (including `F32 -> BF16` narrowing and contiguous-KV handoff shapes
/// at 256 and 1088 positions), respecting `tile_input_channels = 2` and validating every tile's schema.
#[test]
fn aie_scatter_update_uses_three_tile_pipeline_and_passes_handoff_shapes() {
    use poot_graph_plan::AieSchedule;
    use poot_kernelgen::AieRunTiling;

    let caps = xdna_like_caps();
    let cases = [
        (vec![4, 8], vec![2, 8], DType::F32, DType::F32),
        (vec![4, 8], vec![2, 8], DType::BF16, DType::BF16),
        (vec![4, 8], vec![2, 8], DType::I32, DType::I32),
        (vec![4, 8], vec![2, 8], DType::BF16, DType::F32),
        (
            vec![1, 2, 256, 64],
            vec![1, 2, 256, 64],
            DType::BF16,
            DType::BF16,
        ),
        (
            vec![1, 2, 1088, 64],
            vec![1, 2, 1088, 64],
            DType::BF16,
            DType::BF16,
        ),
        (
            vec![1, 2, 1088, 64],
            vec![1, 2, 1088, 64],
            DType::F32,
            DType::F32,
        ),
    ];
    for (base_shape, src_shape, base_dtype, src_dtype) in cases {
        let n_rows = src_shape[0];
        let g = {
            let b = poot_graph_ir::Builder::for_tests();
            let base = b
                .state_input(
                    "base",
                    TensorType::new(base_shape.clone(), base_dtype),
                    poot_graph_ir::StateRole::Positional { axis: 0 },
                )
                .unwrap();
            let src = b
                .constant("src", TensorType::new(src_shape.clone(), src_dtype))
                .unwrap();
            let slots = b
                .constant("slots", TensorType::new(vec![n_rows], DType::I32))
                .unwrap();
            let out = b.scatter_update(base, src, slots).unwrap();
            b.finish(poot_graph_ir::Outputs::new(out).with_state(&[(base, out)]))
                .unwrap()
        };
        let prog = compile_aie_program(&g, caps);
        let [region] = prog.regions() else {
            panic!("one region expected for {base_shape:?} {base_dtype:?}");
        };
        let (recipe, programs) = super::region_link(&prog, region).unwrap();
        super::validate_region_recipe(&recipe, &caps).unwrap();
        assert!(matches!(
            prog.kernel_choice(last_eqn(prog.graph())),
            KernelChoice::Serialized {
                schedule: AieSchedule::Run(run),
                ..
            } if matches!(run.tiling, AieRunTiling::ScatterUpdate { .. })
        ));
        assert!(recipe.tiles().len().is_multiple_of(3));
        for (tile_idx, program) in programs.iter().enumerate() {
            let (reads, writes) = recipe.tile_streams(tile_idx);
            assert!(reads <= 2 && writes <= 2);
            let args: Vec<_> = poot_codegen::try_arg_schema(program.body)
                .unwrap()
                .iter()
                .map(|a| (a.element(), a.access()))
                .collect();
            recipe
                .check_tile(tile_idx, program.body.has_trap(), &args)
                .unwrap();
        }
    }
    // Also verify the multi-head KV padding drop (`ROCm -> XDNA2` handoff stage 1):
    // `Slice { axis: 2, start: 0, end: cap }` over `[1, 2, cap + 64, 64]` BF16/F32 cuts along
    // the row when each outer head exceeds tile memory.
    for (padded, cap, dtype) in [
        (320, 256, DType::BF16),
        (1152, 1088, DType::BF16),
        (1152, 1088, DType::F32),
    ] {
        let g = {
            let b = poot_graph_ir::Builder::for_tests();
            let src = b
                .constant("src", TensorType::new(vec![1, 2, padded, 64], dtype))
                .unwrap();
            let out = b.slice(src, 2, 0, cap).unwrap();
            b.finish(poot_graph_ir::Outputs::new(out)).unwrap()
        };
        let prog = compile_aie_program(&g, caps);
        let [region] = prog.regions() else {
            panic!("one region expected for KV slice {padded}->{cap} {dtype:?}");
        };
        let (recipe, programs) = super::region_link(&prog, region).unwrap();
        super::validate_region_recipe(&recipe, &caps).unwrap();
        assert!(matches!(
            prog.kernel_choice(last_eqn(prog.graph())),
            KernelChoice::Serialized {
                schedule: AieSchedule::Run(run),
                ..
            } if matches!(run.tiling, AieRunTiling::Slice { cut: poot_kernelgen::SliceCut::Row { .. }, .. })
        ));
        for (tile_idx, program) in programs.iter().enumerate() {
            let args: Vec<_> = poot_codegen::try_arg_schema(program.body)
                .unwrap()
                .iter()
                .map(|a| (a.element(), a.access()))
                .collect();
            recipe
                .check_tile(tile_idx, program.body.has_trap(), &args)
                .unwrap();
        }
    }
}

/// POOT-1282: runtime-index `DynamicUpdateSlice` at 1088 KV positions (past `shim_loop_elements = 1023`)
/// streams along the updated axis (`chunk_axis < 1088`) using a 1-word `I32` cursor on roles 0 and 1,
/// compiling cleanly for 64- and 128-token chunks in both `BF16` and `F32` KV caches.
#[test]
fn aie_axis_streamed_dynamic_update_slice_compiles_at_1088_positions() {
    use poot_graph_plan::AieSchedule;
    use poot_kernelgen::AieRunTiling;

    let caps = xdna_like_caps();
    for tokens in [64usize, 128] {
        for kv_dtype in [DType::BF16, DType::F32] {
            let g = graph_of(|b| {
                let base = b
                    .constant("kv", TensorType::new(vec![1, 2, 1088, 64], kv_dtype))
                    .unwrap();
                let upd = b
                    .constant("upd", TensorType::f32(vec![1, 2, tokens, 64]))
                    .unwrap();
                let pos = b
                    .constant("pos", TensorType::new(vec![], DType::I32))
                    .unwrap();
                b.dynamic_update_slice_dyn(base, upd, pos, 2).unwrap()
            });
            let prog = compile_aie_program(&g, caps);
            let [region] = prog.regions() else {
                panic!("one region expected for tokens={tokens} {kv_dtype:?}");
            };
            let (recipe, programs) = super::region_link(&prog, region).unwrap();
            super::validate_region_recipe(&recipe, &caps).unwrap();
            assert!(matches!(
                prog.kernel_choice(last_eqn(prog.graph())),
                KernelChoice::Serialized {
                    schedule: AieSchedule::Run(run),
                    ..
                } if matches!(
                    run.tiling,
                    AieRunTiling::UpdateSlice {
                        chunk_axis,
                        runtime_index: true,
                        ..
                    } if chunk_axis < 1088
                )
            ));
            assert!(recipe.tiles().len().is_multiple_of(3));
            for (tile_idx, program) in programs.iter().enumerate() {
                let (reads, writes) = recipe.tile_streams(tile_idx);
                assert!(reads <= 2 && writes <= 2);
                for body in std::iter::once(program.body).chain(program.carried) {
                    let args: Vec<_> = poot_codegen::try_arg_schema(body)
                        .unwrap()
                        .iter()
                        .map(|a| (a.element(), a.access()))
                        .collect();
                    recipe.check_tile(tile_idx, body.has_trap(), &args).unwrap();
                }
            }
        }
    }
}
