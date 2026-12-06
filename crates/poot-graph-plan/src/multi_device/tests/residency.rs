//! POOT-1274: what `plan_residency` plans (SC-002), how a stage compile conforms to it (SC-003), how the homes
//! are admitted per memory domain (SC-004) and what a staged handoff costs (SC-005). Every row is host-only.

use std::sync::Arc;

use poot_graph_ir::{Builder, ElementwiseBinOp, Graph, Outputs, StateRole, TensorType};
use poot_target::{MemoryDomain, MemoryTopology, Queried, ShareMechanism};

use super::fixtures::*;
use crate::multi_device::accounting::{AccountingError, ByteCategories};
use crate::multi_device::residency::{
    Allocation, ExchangeReason, Home, ResidencyPlan, ResidencyPlanError, plan_residency,
};
use crate::multi_device::topology::{DeviceId, DomainKey};
use crate::staged::{
    DevicePlacement, ExpertPlacement, Partition, StagedCompileError, StagedProgram, TargetSet,
    UnsupportedPartition, compile_staged,
};
use crate::test_support::compile_homed;
use crate::{Capability, CompileError, PlanError, Refusal, ShardRule};

const A: DeviceId = DeviceId(0);
const B: DeviceId = DeviceId(1);
const STATES: [&str; 4] = ["kv.k", "kv.v", "pool", "mix"];

/// The bytes of a `[1, HEADS, positions, HEAD_DIM]` f32 cache.
fn cache_bytes(positions: usize) -> u64 {
    (HEADS * positions * HEAD_DIM * 4) as u64
}

/// The bytes of the pool and of the recurrent matrix, which every target stores as declared.
const POOL_AND_MIX: u64 = (64 * 8 * HEAD_DIM * 4 + HEAD_DIM * 4) as u64;

fn plan(targets: &TargetSet, count: u32) -> Result<ResidencyPlan, ResidencyPlanError> {
    plan_residency(&step_graph(), targets, &devices(count), &options())
}

/// `graph` compiled for `device` alone of `targets`, under `residency`.
fn compile(
    graph: &Graph,
    targets: &TargetSet,
    device: DeviceId,
    residency: Option<Arc<ResidencyPlan>>,
) -> Result<StagedProgram, StagedCompileError> {
    compile_homed(graph, targets, device, residency, &options())
}

/// Every state of the one-stage `program`: its name, the stored shape of its input and of its next value.
fn stored_states(program: &StagedProgram) -> Vec<(String, Vec<usize>, Vec<usize>)> {
    let (_, _, stage) = program.stages().next().expect("one stage");
    let graph = stage.graph();
    graph
        .state_pairs()
        .map(|pair| {
            (
                graph.meta(pair.input).name().unwrap().into_owned(),
                graph.aval(pair.input).shape.clone(),
                graph.aval(pair.output).shape.clone(),
            )
        })
        .collect()
}

/// The stored position extents of the K and V caches of the one-stage `program`, input and next value.
fn cache_extents(program: &StagedProgram) -> Vec<usize> {
    stored_states(program)
        .iter()
        .filter(|(name, ..)| name.starts_with("kv."))
        .flat_map(|(_, input, next)| [input[2], next[2]])
        .collect()
}

/// The program stores every state in the home `plan` gives it on `device`.
fn assert_conforms(plan: &ResidencyPlan, device: DeviceId, program: &StagedProgram) {
    let states = stored_states(program);
    assert_eq!(states.len(), STATES.len());
    for (name, input, next) in states {
        let home = plan.home_on(&name, device).expect("a home on the device");
        assert_eq!(input, home.stored.aval.shape, "{name} on {device:?}: input");
        assert_eq!(next, home.stored.aval.shape, "{name} on {device:?}: next");
    }
}

fn homes<'p>(plan: &'p ResidencyPlan, name: &str) -> &'p [Home] {
    &plan
        .states()
        .iter()
        .find(|state| state.name == name)
        .expect("a planned state")
        .homes
}

/// The plan of a one-device executable: one home per state, on that device, in the form its compile stores when
/// no residency is planned. The device needs no measured budget.
///
/// Mutation: in `kv_storage` ask `group_stores` with no channel data (`None`); the camping device is offered
/// the declared extent it camps on, and its plan stores 512 positions where its compile stores 513.
#[test]
fn a_one_device_plan_is_the_devices_own_choice() {
    for (target, extent) in [(plain(), 512), (camping(), 513), (declining(), 512)] {
        let targets = TargetSet::single(A, with_budget(target, None));
        let planned = plan(&targets, 1).expect("one device plans");
        let own = compile(&step_graph(), &targets, A, None).expect("compiles");
        assert_eq!(cache_extents(&own), [extent; 4], "{target:?}");
        assert_conforms(&planned, A, &own);
        for state in planned.states() {
            assert_eq!(state.homes.len(), 1);
            assert_eq!(state.homes[0].allocation, Allocation::Own(A));
        }
        assert!(planned.handoffs().is_empty());
    }
}

/// SC-002: over two devices whose legal KV extents intersect, every state has one shared home in a form legal
/// on both. The first device alone would store the capacity; the second cannot, so the shared caches store one
/// position more, and both devices compile against the homes.
///
/// Mutation: in `draft_homes` give a joined home the first device's layouts without intersecting them
/// (`common = home.layouts.clone()`): the shared caches keep 512 positions and the camping device's compile
/// refuses.
#[test]
fn devices_whose_extents_intersect_share_one_home_legal_on_both() {
    let targets = set(&[(plain(), exporter()), (camping(), importer())]);
    let planned = plan(&targets, 2).expect("the devices share");
    let programs: Vec<_> = [A, B]
        .into_iter()
        .map(|device| {
            let residency = Some(Arc::new(planned.clone()));
            compile(&step_graph(), &targets, device, residency)
                .unwrap_or_else(|error| panic!("{device:?} compiles against its homes: {error}"))
        })
        .collect();
    assert_eq!(
        planned.states().iter().map(|s| &s.name).collect::<Vec<_>>(),
        STATES
    );
    for name in STATES {
        let [home] = homes(&planned, name) else {
            panic!("{name}: one home, got {:?}", homes(&planned, name));
        };
        assert_eq!(
            home.allocation,
            Allocation::Shared {
                exporter: A,
                importers: vec![B],
                mechanism: ShareMechanism::DmaBuf,
            },
            "{name}"
        );
    }
    assert_eq!(homes(&planned, "kv.k")[0].stored.aval.shape[2], 513);
    assert_eq!(homes(&planned, "kv.v")[0].stored.aval.shape[2], 513);
    assert!(planned.handoffs().is_empty(), "one home, nothing to move");
    for (device, program) in [A, B].into_iter().zip(&programs) {
        assert_conforms(&planned, device, program);
    }
}

/// SC-002: over two devices whose legal KV extents are disjoint, each cache has two homes, one in each
/// device's form, joined by a staged handoff each way that says the forms disagree; the pool and the recurrent
/// matrix, which both store as declared, stay shared. Both devices compile against their homes.
///
/// Mutation: report `ExchangeReason::Topology` for every handoff; the reason assertion goes red.
#[test]
fn devices_with_disjoint_cache_extents_stage_the_caches_and_share_the_rest() {
    let targets = set(&[(camping(), exporter()), (declining(), importer())]);
    let planned = plan(&targets, 2).expect("the devices stage the caches");
    for name in ["kv.k", "kv.v"] {
        let [first, second] = homes(&planned, name) else {
            panic!("{name}: two homes, got {:?}", homes(&planned, name));
        };
        assert_eq!(first.allocation, Allocation::Own(A));
        assert_eq!(second.allocation, Allocation::Own(B));
        assert_eq!(
            (first.stored.aval.shape[2], second.stored.aval.shape[2]),
            (513, 512)
        );
        let moves: Vec<_> = planned
            .handoffs()
            .iter()
            .filter(|handoff| [first.id, second.id].contains(&handoff.from))
            .map(|handoff| {
                (
                    handoff.from,
                    handoff.to,
                    handoff.row_bytes,
                    handoff.reason.clone(),
                )
            })
            .collect();
        let disagrees = ExchangeReason::StorageDisagrees {
            state: name.to_string(),
        };
        assert_eq!(
            moves,
            [
                (first.id, second.id, cache_bytes(513), disagrees.clone()),
                (second.id, first.id, cache_bytes(512), disagrees),
            ]
        );
    }
    for name in ["pool", "mix"] {
        let [home] = homes(&planned, name) else {
            panic!("{name}: one home, got {:?}", homes(&planned, name));
        };
        assert!(
            matches!(home.allocation, Allocation::Shared { .. }),
            "{name}"
        );
    }
    assert_eq!(planned.handoffs().len(), 4);
    let mut ids: Vec<_> = planned
        .states()
        .iter()
        .flat_map(|state| state.homes.iter().map(|home| home.id.0))
        .collect();
    ids.sort_unstable();
    assert_eq!(ids, (0..6).collect::<Vec<_>>(), "each home has its own id");
    let residency = Some(Arc::new(planned.clone()));
    for device in [A, B] {
        let program = compile(&step_graph(), &targets, device, residency.clone())
            .unwrap_or_else(|error| panic!("{device:?} compiles against its homes: {error}"));
        assert_conforms(&planned, device, &program);
    }
}

/// The plan states what an exchange through its shared homes costs: each ordered pair of devices once, however
/// many states they share, and none where every device holds homes of its own.
///
/// Mutations, each red: list an exchange for every home (drop the `seen` test in `shared_exchanges`); cost the
/// reader's wait for the writer's.
#[test]
fn a_plan_states_the_cost_of_each_shared_exchange_once() {
    let measured = |mut memory: MemoryTopology, visibility, wait| {
        memory.visibility_ns = Queried::Known(visibility);
        memory.completion_wait_ns = Queried::Known(wait);
        memory
    };
    let targets = set(&[
        (plain(), measured(exporter(), 1_000, 10_000)),
        (plain(), measured(importer(), 2_000, 30_000)),
    ]);
    let planned = plan(&targets, 2).expect("the devices share");
    let listed: Vec<_> = planned
        .exchanges()
        .iter()
        .map(|exchange| {
            let seconds = exchange.cost.seconds().expect("every term measured");
            (
                exchange.writer,
                exchange.reader,
                (seconds * 1e9).round() as u64,
            )
        })
        .collect();
    assert_eq!(listed, [(A, B, 13_000), (B, A, 33_000)]);

    let apart = set(&[(plain(), unshared()), (plain(), unshared())]);
    assert_eq!(plan(&apart, 2).expect("the devices stage").exchanges(), []);
}

/// Devices that can share nothing hold a home each, whatever their forms, and the handoffs say the topology
/// is why.
#[test]
fn devices_with_no_mechanism_hold_a_home_each_for_topology() {
    let targets = set(&[(plain(), unshared()), (camping(), unshared())]);
    let planned = plan(&targets, 2).expect("the devices stage");
    for name in STATES {
        assert_eq!(homes(&planned, name).len(), 2, "{name}");
    }
    assert_eq!(planned.handoffs().len(), 8);
    assert!(
        planned
            .handoffs()
            .iter()
            .all(|handoff| handoff.reason == ExchangeReason::Topology)
    );
}

/// The allocation of each home of every state over three `Host` devices of one target with the topologies
/// `memory`, which must be the same for every state.
fn three_device_allocations(memory: [MemoryTopology; 3]) -> Vec<Allocation> {
    let targets = set(&memory.map(|memory| (plain(), memory)));
    let planned = plan(&targets, 3).expect("three devices plan");
    let allocations = |name| -> Vec<Allocation> {
        homes(&planned, name)
            .iter()
            .map(|home| home.allocation.clone())
            .collect()
    };
    for name in STATES {
        assert_eq!(allocations(name), allocations("mix"), "{name}");
    }
    allocations("mix")
}

/// The one allocation `exporter` shares with `importers`.
fn shared_by(exporter: u32, importers: [u32; 2]) -> Allocation {
    Allocation::Shared {
        exporter: DeviceId(exporter),
        importers: importers.map(DeviceId).to_vec(),
        mechanism: ShareMechanism::DmaBuf,
    }
}

/// A third device that imports what the home's exporter offers joins it.
///
/// Mutation: let only the first two devices share a home (join a home of one device only); the third takes a
/// home of its own.
#[test]
fn a_third_device_that_imports_joins_the_home() {
    assert_eq!(
        three_device_allocations([exporter(), importer(), importer()]),
        [shared_by(0, [1, 2])]
    );
}

/// The exporter is a device all the others import from: where the first two could share either way and the
/// third cannot import, the third exports.
///
/// Mutation: keep the exporter the first two devices chose; the third device takes a home of its own.
#[test]
fn a_home_takes_an_exporter_all_its_devices_import_from() {
    let host = |export, import| memory(MemoryDomain::Host, export, import);
    assert_eq!(
        three_device_allocations([
            host(DMA_BUF, DMA_BUF),
            host(DMA_BUF, DMA_BUF),
            host(DMA_BUF, &[]),
        ]),
        [shared_by(2, [0, 1])]
    );
}

/// A third device that imports nothing the home's exporter offers holds a home of its own, joined to the shared
/// one by handoffs that say the topology is why.
///
/// Mutation: let a later device join a home whatever it imports; there is one home.
#[test]
fn a_third_device_that_can_share_nothing_holds_its_own_home() {
    let allocations = three_device_allocations([exporter(), importer(), unshared()]);
    assert_eq!(
        allocations,
        [
            Allocation::Shared {
                exporter: A,
                importers: vec![B],
                mechanism: ShareMechanism::DmaBuf,
            },
            Allocation::Own(DeviceId(2)),
        ]
    );
}

/// SC-003: a stage compile under a planned residency stores each state it reads and commits in its home's
/// form, where its own choice differs: the device with no channel data would store 512 positions and stores 513.
///
/// Mutation: ignore `Partition::residency` (`compile_stage` passes no homes); the program stores 512.
#[test]
fn a_stage_compile_stores_the_homes_form_where_its_own_choice_differs() {
    let targets = set(&[(plain(), exporter()), (camping(), importer())]);
    let planned = Arc::new(plan(&targets, 2).expect("the devices share"));
    let own = compile(&step_graph(), &targets, A, None).expect("compiles");
    assert_eq!(cache_extents(&own), [512; 4]);
    let homed = compile(&step_graph(), &targets, A, Some(planned)).expect("compiles");
    assert_eq!(cache_extents(&homed), [513; 4]);
}

/// The typed refusal of a compile that cannot take a home.
fn refusal(result: Result<StagedProgram, StagedCompileError>) -> Refusal {
    match result {
        Err(StagedCompileError::Compile(CompileError::Plan(plan))) => match *plan {
            PlanError::Refused(refusal) => *refusal,
            other => panic!("expected a refusal, got {other}"),
        },
        Err(other) => panic!("expected a planner refusal, got {other}"),
        Ok(program) => panic!(
            "a program was compiled, storing {:?}",
            stored_states(&program)
        ),
    }
}

/// SC-003: a target that cannot use a home's form refuses the compile, naming the state, the device and the
/// equation in the way: a plan made for a camping device stores 513 positions, which a target whose attention
/// stays decomposed reads by position; a plan that stores 512 camps on the camping target.
///
/// Mutation: in `homed_pads` take the asked extent without `group_stores`, and drop `check_state_homes`; the
/// first compile stores 513 positions under a reader of all of them and the second pads nothing.
#[test]
fn a_target_that_cannot_take_a_home_refuses_naming_the_state_and_device() {
    let padded = set(&[(plain(), exporter()), (camping(), importer())]);
    let exact = set(&[(plain(), exporter()), (declining(), importer())]);
    for (planned_on, compiled_on, device) in [
        (
            &padded,
            set(&[(declining(), exporter()), (camping(), importer())]),
            A,
        ),
        (
            &exact,
            set(&[(plain(), exporter()), (camping(), importer())]),
            B,
        ),
    ] {
        let planned = Arc::new(plan(planned_on, 2).expect("the devices share"));
        let refused = refusal(compile(&step_graph(), &compiled_on, device, Some(planned)));
        assert_eq!(
            refused.missing,
            Capability::StateStorage {
                state: "kv.k".to_string(),
                device,
            }
        );
        let target = compiled_on.devices()[device.0 as usize].1;
        assert_eq!(refused.target, target.id());
    }
}

/// The states of [`step_graph`] with no attention reading the caches together: the key cache is only written,
/// and the value cache is also summed, which holds it at its declared extent.
fn uncoupled_graph() -> Graph {
    let b = Builder::for_tests();
    let state =
        |name, shape: Vec<usize>, role| b.state_input(name, TensorType::f32(shape), role).unwrap();
    let cache = vec![1, HEADS, CAPACITY, HEAD_DIM];
    let key = state("kv.k", cache.clone(), StateRole::Positional { axis: 2 });
    let value = state("kv.v", cache, StateRole::Positional { axis: 2 });
    let pool = state(
        "pool",
        vec![64, 8, HEAD_DIM],
        StateRole::Positional { axis: 0 },
    );
    let mix = state("mix", vec![1, HEAD_DIM], StateRole::Recurrent);
    let row = TensorType::f32(vec![1, HEADS, 1, HEAD_DIM]);
    let row = b.constant("row", row).unwrap();
    let written = b.dynamic_update_slice(key, row, 0, 2).unwrap();
    let total = b.reduce(poot_graph_ir::RedOp::Sum, value, 2, true).unwrap();
    b.finish(Outputs::new(total).with_state(&[
        (key, written),
        (value, value),
        (pool, pool),
        (mix, mix),
    ]))
    .unwrap()
}

/// Caches one attention reads together keep one extent: an entry that couples two caches cannot take homes that
/// store them differently, though this target can store either cache either way, and is refused naming the
/// second. The homes come from a graph that holds the value cache at its capacity while the camping device
/// stores one position more of the key cache.
///
/// Mutation: drop `homed_pads`'s comparison with the group's other home; the key cache alone grows, and the
/// attention's key and value no longer agree.
#[test]
fn caches_one_attention_reads_cannot_take_homes_of_different_extents() {
    let targets = set(&[(camping(), exporter()), (plain(), importer())]);
    let planned = plan_residency(&uncoupled_graph(), &targets, &devices(2), &options())
        .expect("the devices share");
    let extents = ["kv.k", "kv.v"].map(|name| homes(&planned, name)[0].stored.aval.shape[2]);
    assert_eq!(extents, [513, 512]);
    let refused = refusal(compile(&step_graph(), &targets, B, Some(Arc::new(planned))));
    assert_eq!(
        refused.missing,
        Capability::StateStorage {
            state: "kv.v".to_string(),
            device: B,
        }
    );
}

/// An entry of the same executable that reads a cache by logical position cannot take a padded home.
#[test]
fn an_entry_that_reads_a_padded_cache_by_position_is_refused() {
    let targets = set(&[(plain(), exporter()), (camping(), importer())]);
    let planned = Arc::new(plan(&targets, 2).expect("the devices share"));
    let b = Builder::for_tests();
    let shape = TensorType::f32(vec![1, HEADS, CAPACITY, HEAD_DIM]);
    let cache = b
        .state_input("kv.k", shape, StateRole::Positional { axis: 2 })
        .unwrap();
    let total = b.reduce(poot_graph_ir::RedOp::Sum, cache, 2, true).unwrap();
    let graph = b
        .finish(Outputs::new(total).with_state(&[(cache, cache)]))
        .unwrap();
    let refused = refusal(compile(&graph, &targets, A, Some(planned)));
    assert_eq!(refused.eqn, total.id());
    assert_eq!(
        refused.missing,
        Capability::StateStorage {
            state: "kv.k".to_string(),
            device: A,
        }
    );
}

/// A state no equation touches has no equation for a refusal to name, and is refused all the same.
#[test]
fn an_untouched_state_that_cannot_take_its_home_is_refused_by_name() {
    let b = Builder::for_tests();
    let shape = TensorType::f32(vec![1, HEADS, CAPACITY, HEAD_DIM]);
    let cache = b
        .state_input("kv.k", shape, StateRole::Positional { axis: 2 })
        .unwrap();
    let x = b.constant("x", TensorType::f32(vec![4])).unwrap();
    let out = b.binary(ElementwiseBinOp::Add, x, x).unwrap();
    let graph = b
        .finish(Outputs::new(out).with_state(&[(cache, cache)]))
        .unwrap();
    let exact = set(&[(plain(), exporter()), (plain(), importer())]);
    let planned = plan_residency(&graph, &exact, &devices(2), &options()).expect("plans");
    let camping_set = set(&[(plain(), exporter()), (camping(), importer())]);
    let result = compile(&graph, &camping_set, B, Some(Arc::new(planned))).map(|_| ());
    assert!(
        matches!(
            &result,
            Err(StagedCompileError::Compile(CompileError::Plan(error)))
                if matches!(&**error, PlanError::UntouchedStateStorage { state, device }
                    if state == "kv.k" && *device == B)
        ),
        "{result:?}"
    );
}

/// A tensor-parallel group under a planned residency is refused: each rank holds its own share of a state.
///
/// Mutation: refuse a planned residency over a pipeline only; the group is cut and the compile does not name the
/// residency.
#[test]
fn a_planned_residency_refuses_a_tensor_parallel_group() {
    let targets = set(&[(plain(), exporter()), (plain(), importer())]);
    let planned = Arc::new(plan(&targets, 2).expect("two devices share"));
    let ranks = Partition {
        experts: ExpertPlacement::AllResident,
        devices: DevicePlacement::Tensor {
            rule: ShardRule::Megatron,
            devices: vec![A, B],
            weights: Arc::default(),
        },
        residency: Some(planned),
    };
    let result = compile_staged(&step_graph(), &targets, &ranks, &options()).map(|_| ());
    assert!(
        matches!(
            result,
            Err(StagedCompileError::Unsupported(
                UnsupportedPartition::PlannedResidencyOverDividedState
            ))
        ),
        "{result:?}"
    );
}

/// A planned residency places whole states on single devices: a pipeline under one is refused, and so is a
/// stage on a device the plan gives no home.
#[test]
fn a_planned_residency_refuses_a_pipeline_and_a_device_it_does_not_cover() {
    let targets = set(&[
        (plain(), exporter()),
        (plain(), importer()),
        (plain(), importer()),
    ]);
    let planned = Arc::new(plan(&targets, 2).expect("two devices share"));
    let pipeline = Partition {
        experts: ExpertPlacement::AllResident,
        devices: DevicePlacement::Pipeline {
            after_layers: vec![0],
            devices: vec![A, B],
        },
        residency: Some(Arc::clone(&planned)),
    };
    assert!(matches!(
        compile_staged(&step_graph(), &targets, &pipeline, &options()),
        Err(StagedCompileError::Unsupported(
            UnsupportedPartition::PlannedResidencyOverDividedState
        ))
    ));
    assert!(matches!(
        compile(&step_graph(), &targets, DeviceId(2), Some(planned)),
        Err(StagedCompileError::NoStateHome { state, device: DeviceId(2) }) if state == "kv.k"
    ));
}

fn state_bytes(state: u64) -> ByteCategories {
    ByteCategories {
        state,
        ..ByteCategories::default()
    }
}

/// The refusal of a plan one byte over the memory of `domain`.
fn over(targets: &TargetSet, domain: DomainKey, required: u64) {
    match plan(targets, 2) {
        Err(ResidencyPlanError::Capacity(AccountingError::CapacityExceeded {
            domain: refused,
            required: needed,
            capacity,
        })) => assert_eq!(
            (refused, needed, capacity),
            (domain, required, required - 1)
        ),
        other => panic!("expected CapacityExceeded, got {other:?}"),
    }
}

/// SC-004: two `Host` devices that share every home hold each state once in the one `Host` domain: a host
/// memory of exactly those bytes admits the plan, and one byte less is refused naming the domain.
///
/// Mutation: key `admit_homes`'s footprints by device and count each home on every device that reaches it; two
/// footprints each hold the shared states, and both assertions go red.
#[test]
fn a_shared_home_counts_once_in_its_domain() {
    let shared = 2 * cache_bytes(513) + POOL_AND_MIX;
    let targets = |host| {
        set(&[
            (plain(), on_host(exporter(), host)),
            (camping(), on_host(importer(), host)),
        ])
    };
    let planned = plan(&targets(shared), 2).expect("exactly the shared bytes fit");
    assert_eq!(
        planned.footprints(),
        [(DomainKey::Host, state_bytes(shared))]
    );
    over(&targets(shared - 1), DomainKey::Host, shared);
}

/// SC-004: staged states count once per home: two `Host` devices sum into their one domain, which refuses what
/// each device's own share would pass, and a `Local` device's homes count in its own domain, which holds its
/// budget.
#[test]
fn a_staged_state_counts_once_per_home() {
    let own = |positions| 2 * cache_bytes(positions) + POOL_AND_MIX;
    let both = own(512) + own(513);
    let host = |memory| host_pair(GIB, GIB, memory);
    let planned = plan(&host(both), 2).expect("both homes fit");
    assert_eq!(planned.footprints(), [(DomainKey::Host, state_bytes(both))]);
    over(&host(both - 1), DomainKey::Host, both);

    let local = memory(MemoryDomain::Local, &[], &[]);
    let split = |budget| {
        set(&[
            (plain(), unshared()),
            (with_budget(camping(), Some(budget)), local),
        ])
    };
    let planned = plan(&split(own(513)), 2).expect("each memory holds its own homes");
    assert_eq!(
        planned.footprints(),
        [
            (DomainKey::Host, state_bytes(own(512))),
            (DomainKey::Device(B), state_bytes(own(513))),
        ]
    );
    over(&split(own(513) - 1), DomainKey::Device(B), own(513));
}

/// `topology` on a host of `bytes` of memory.
fn on_host(topology: MemoryTopology, bytes: u64) -> MemoryTopology {
    topology.on_host_of(Queried::Known(bytes))
}

/// Two `Host` devices that share nothing, with the budgets `first` and `second`, on a host of `host` bytes.
fn host_pair(first: u64, second: u64, host: u64) -> TargetSet {
    set(&[
        (with_budget(plain(), Some(first)), on_host(unshared(), host)),
        (
            with_budget(camping(), Some(second)),
            on_host(unshared(), host),
        ),
    ])
}

/// A budget is a ceiling on what its device allocates, not the size of any memory: a device whose ceiling is
/// unlimited (an NPU under an unlimited locked-memory limit) does not make the memory it shares unlimited.
/// The `Host` domain holds what the host's memory does.
///
/// Mutation: take a domain's capacity from the largest budget of its devices; the unlimited ceiling admits one
/// byte more than the host holds.
#[test]
fn an_unlimited_ceiling_does_not_enlarge_the_host_memory() {
    let own = |positions| 2 * cache_bytes(positions) + POOL_AND_MIX;
    let both = own(512) + own(513);
    plan(&host_pair(u64::MAX, GIB, both), 2).expect("the host holds both devices' homes");
    match plan(&host_pair(u64::MAX, GIB, both - 1), 2) {
        Err(ResidencyPlanError::Capacity(AccountingError::CapacityExceeded {
            domain,
            required,
            capacity,
        })) => assert_eq!(
            (domain, required, capacity),
            (DomainKey::Host, both, both - 1)
        ),
        other => panic!("expected CapacityExceeded, got {other:?}"),
    }
}

/// A host whose memory no device sizes has no known capacity, and a split over it is refused through
/// `plan_residency`, though every device's budget would hold its homes.
///
/// Mutation: read an unknown figure as unlimited in `capacity`; the plan is admitted.
#[test]
fn a_split_over_a_host_memory_of_unknown_size_is_refused() {
    let unsized_host = MemoryTopology {
        host_memory_bytes: Queried::Unknown,
        ..unshared()
    };
    let targets = set(&[(plain(), unsized_host), (camping(), unsized_host)]);
    assert!(matches!(
        plan(&targets, 2),
        Err(ResidencyPlanError::Capacity(
            AccountingError::UnknownCapacity {
                domain: DomainKey::Host,
                reason: crate::multi_device::CapacityUnknown::MissingFigure {
                    device: Some(DeviceId(0)),
                },
            }
        ))
    ));
}

/// Neither does the smallest ceiling, or the largest, cap the memory two devices share: each ceiling bounds
/// what its own device addresses, and the host's memory holds the sum.
///
/// Mutation: take a domain's capacity from the smallest, or the largest, budget of its devices; the plan is
/// refused though each device's homes fit its ceiling and the host holds both.
#[test]
fn ceilings_that_each_fit_their_own_homes_do_not_cap_the_host_memory() {
    let own = |positions| 2 * cache_bytes(positions) + POOL_AND_MIX;
    let both = own(512) + own(513);
    plan(&host_pair(own(512), own(513), both), 2)
        .expect("each ceiling fits, and the host holds both");
}

/// A split over a device with no measured budget is refused, never read as unlimited.
#[test]
fn a_split_over_a_device_of_unknown_budget_is_refused() {
    let targets = set(&[
        (plain(), exporter()),
        (with_budget(camping(), None), importer()),
    ]);
    assert!(matches!(
        plan(&targets, 2),
        Err(ResidencyPlanError::UnknownBudget(B))
    ));
}

/// SC-005: a staged handoff's bytes are those of the planned storage: a row of the padded cache moves 513
/// positions, more than the 512 it declares. (The seconds a copy takes are the compiled program's own, read
/// from its transfers: `a_staged_transfer_costs_the_planned_bytes_over_every_hop` in the handoff rows.)
///
/// Mutation: take `row_bytes` from the declared aval in `plan_residency`; the padded row moves 512 positions
/// and the bytes row goes red.
#[test]
fn a_staged_handoff_moves_the_planned_bytes_of_a_row() {
    let targets = set(&[(camping(), unshared()), (declining(), unshared())]);
    let planned = plan(&targets, 2).expect("plans");
    let [padded, _] = homes(&planned, "kv.k") else {
        panic!("two homes");
    };
    let handoff = planned
        .handoffs()
        .iter()
        .find(|handoff| handoff.from == padded.id)
        .expect("the padded home hands off");
    let declared = &planned.states()[0].declared;
    assert_eq!(declared.shape[2], 512);
    assert_eq!(handoff.row_bytes, cache_bytes(513));
}

/// POOT-1690 (R2): when two handles sit at the same [`poot_target::PciAddress`] (such as ROCm + Vulkan or
/// Vulkan + wgpu on one iGPU), `plan_residency` holds their distinct homes together against that physical GPU's
/// pool ceiling (`max` of the handles' budgets) even when `Host` `MemTotal` holds the sum, while a home they
/// genuinely share through dma-buf is counted once on that PCI GPU.
///
/// Mutations, each red: omit `on_pci` in `admit_homes` (the unshared `pool_ceiling - 1` case is admitted); sum
/// `addressed` by `pci` without deduplicating shared homes (the shared `exporter + importer` case double-counts
/// `2 * per_device > per_device` and is refused).
#[test]
fn two_handles_at_one_pci_address_share_its_pool_ceiling_and_count_a_shared_home_once() {
    let igpu = poot_target::PciAddress {
        domain: 0,
        bus: 0xc6,
        device: 0,
        function: 0,
    };
    let per_device = 2 * cache_bytes(512) + POOL_AND_MIX;
    let unshared_igpu = unshared().at_pci(Queried::Known(igpu));

    let exact = set(&[
        (with_budget(plain(), Some(2 * per_device)), unshared_igpu),
        (with_budget(plain(), Some(per_device)), unshared_igpu),
    ]);
    plan(&exact, 2).expect("the shared GPU pool holds exactly both separate homes");

    let short = set(&[
        (
            with_budget(plain(), Some(2 * per_device - 1)),
            unshared_igpu,
        ),
        (with_budget(plain(), Some(per_device)), unshared_igpu),
    ]);
    assert!(matches!(
        plan(&short, 2),
        Err(ResidencyPlanError::Capacity(
            AccountingError::SharedDeviceCapacityExceeded {
                pci,
                required,
                usable,
            }
        )) if pci == igpu && required == 2 * per_device && usable == 2 * per_device - 1
    ));

    let shared_pair = set(&[
        (
            with_budget(plain(), Some(per_device)),
            exporter().at_pci(Queried::Known(igpu)),
        ),
        (
            with_budget(plain(), Some(per_device)),
            importer().at_pci(Queried::Known(igpu)),
        ),
    ]);
    plan(&shared_pair, 2).expect("a dma-buf shared home on one PCI GPU is counted once, not twice");
}
