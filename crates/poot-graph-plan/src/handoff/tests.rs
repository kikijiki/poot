//! POOT-1275: what [`compile_handoff`] builds. Every row is host-only: the compiled stages run on the CPU
//! oracle, one after the other, each over its own device's copy of every state, and every element of every
//! state of the reading device is compared.

use std::collections::{BTreeMap, HashMap};
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

use poot_eval::{EvalOptions, Value, eval};
use poot_graph_ir::analysis::NumericsProperty;
use poot_graph_ir::ops::{AttentionKeys, MaskedAttention, attention_live, causal_mask_from_pos};
use poot_graph_ir::{
    Atom, Builder, EditError, ElementwiseBinOp, Eqn, Graph, IndexRange, OpKind, Outputs, Scalar,
    Slot, SlotKey, StateRole, Storage, TensorType, ValueId, ValueMeta,
};
use poot_target::{
    AieCaps, AieTargetId, MemoryDomain, MemoryTopology, Queried, VpuCaps, VpuTargetId,
};
use poot_tensor::float::{bf16_to_f32, f16_to_f32, f32_to_f16};
use poot_tensor::{DType, HostTensor};
use poot_test_util::fill;

use super::{
    HandoffCapacity, HandoffError, HandoffIndex, HandoffRows, HandoffRowsError, compile_handoff,
};
use crate::multi_device::exchange::Route;
use crate::multi_device::residency::{ResidencyPlan, plan_residency};
use crate::multi_device::tests::fixtures::{
    CAPACITY, GIB, HEAD_DIM, HEADS, camping, declining, devices, exporter, importer, link, memory,
    options, plain, set, unshared,
};
use crate::multi_device::topology::DeviceId;
use crate::staged::{StagedCompileError, StagedProgram, TargetSet};
use crate::{
    Capability, CompileOptions, KernelChoice, NpuHandle, NpuLowering, NpuRegionRefusal, NpuTarget,
    Plan, Region, Target,
};

const A: DeviceId = DeviceId(0);
const B: DeviceId = DeviceId(1);
const C: DeviceId = DeviceId(2);
/// The sequences of the step.
const ROWS: usize = 4;
/// The slots of the paged pool.
const POOL: usize = 64;

/// The rows one run moves, by index: the row ids, and the entry's count of that index.
struct Selection {
    index: HandoffIndex,
    selected: &'static [usize],
    /// The read words of the padding entries: rows the run does not move, so a copy of one would show.
    padding_reads: &'static [usize],
}

impl Selection {
    fn count(&self) -> usize {
        self.selected.len() + self.padding_reads.len()
    }

    fn read_words(&self) -> Vec<i32> {
        self.selected
            .iter()
            .chain(self.padding_reads)
            .map(|&row| row as i32)
            .collect()
    }

    fn write_words(&self) -> Vec<i32> {
        let padding = std::iter::repeat_n(-1, self.padding_reads.len());
        self.selected
            .iter()
            .map(|&row| row as i32)
            .chain(padding)
            .collect()
    }
}

/// Rows of the [`ROWS`] sequences.
const SEQUENCES: Selection = Selection {
    index: HandoffIndex::Rows,
    selected: &[2, 0],
    padding_reads: &[1],
};
/// Slots of the [`POOL`]-slot pool.
const SLOTS: Selection = Selection {
    index: HandoffIndex::PoolSlots,
    selected: &[5, 17, 3],
    padding_reads: &[9, 40],
};

fn count(selection: &Selection) -> NonZeroUsize {
    NonZeroUsize::new(selection.count()).unwrap()
}

fn capacity() -> HandoffCapacity {
    HandoffCapacity {
        rows: count(&SEQUENCES),
        pool_slots: Some(count(&SLOTS)),
    }
}

/// One decode step over [`ROWS`] sequences with every kind of state a handoff moves: contiguous K and V caches
/// of `kv` elements written at `Slot::Pos` and read by one attention, a paged `[POOL, 8, HEAD_DIM]` pool
/// written at a slot, and a recurrent `[ROWS, HEAD_DIM]` matrix.
fn step_graph(kv: DType) -> Graph {
    let b = Builder::for_tests();
    let constant =
        |name: &str, dtype, shape: Vec<usize>| b.constant(name, TensorType::new(shape, dtype));
    let query = constant("q", DType::F32, vec![ROWS, HEADS, 1, HEAD_DIM]).unwrap();
    let new_key = constant("new_k", kv, vec![ROWS, HEADS, 1, HEAD_DIM]).unwrap();
    let new_value = constant("new_v", kv, vec![ROWS, HEADS, 1, HEAD_DIM]).unwrap();
    let pos = b
        .slot_ranged(
            Slot::Pos,
            TensorType::new(vec![ROWS, 1], DType::I32),
            IndexRange::below(CAPACITY).unwrap(),
        )
        .unwrap();
    let at = b.reshape(b.slice(pos, 0, 0, 1).unwrap(), vec![]).unwrap();
    let cache = |name: &str| {
        b.state_input(
            name,
            TensorType::new(vec![ROWS, HEADS, CAPACITY, HEAD_DIM], kv),
            StateRole::Positional { axis: 2 },
        )
        .unwrap()
    };
    let (key_in, value_in) = (cache("kv.k"), cache("kv.v"));
    let key = b.dynamic_update_slice_dyn(key_in, new_key, at, 2).unwrap();
    let value = b
        .dynamic_update_slice_dyn(value_in, new_value, at, 2)
        .unwrap();
    let mask = causal_mask_from_pos(&b, pos, CAPACITY, None).unwrap();
    let live = b
        .binary_scalar(
            ElementwiseBinOp::Add,
            b.reshape(pos, vec![ROWS]).unwrap(),
            Scalar::I32(1),
        )
        .unwrap();
    // A two-byte cache is read widened, as the tracers read one.
    let widened = |cache| {
        if kv == DType::F32 {
            cache
        } else {
            b.cast(cache, DType::F32).unwrap()
        }
    };
    let attended = attention_live(
        &b,
        MaskedAttention {
            q: query,
            keys: AttentionKeys::Single(widened(key)),
            v: widened(value),
            mask,
            n_rep: 1,
            scale: 0.125,
            attn_logit_softcap: None,
            sinks: None,
        },
        live,
    )
    .unwrap()
    .out;

    let pool_in = b
        .state_input(
            "pool",
            TensorType::f32(vec![POOL, 8, HEAD_DIM]),
            StateRole::Positional { axis: 0 },
        )
        .unwrap();
    let row = constant("pool_row", DType::F32, vec![1, 8, HEAD_DIM]).unwrap();
    let slot = b.slot(Slot::Token, TensorType::scalar(DType::I32)).unwrap();
    let pool = b.dynamic_update_slice_dyn(pool_in, row, slot, 0).unwrap();

    let mix_in = b
        .state_input(
            "mix",
            TensorType::f32(vec![ROWS, HEAD_DIM]),
            StateRole::Recurrent,
        )
        .unwrap();
    let drive = constant("drive", DType::F32, vec![ROWS, HEAD_DIM]).unwrap();
    let mix = b.binary(ElementwiseBinOp::Add, mix_in, drive).unwrap();

    b.finish(Outputs::new(attended).with_state(&[
        (key_in, key),
        (value_in, value),
        (pool_in, pool),
        (mix_in, mix),
    ]))
    .unwrap()
}

fn planned(
    graph: &Graph,
    targets: &TargetSet,
    count: u32,
    options: &CompileOptions,
) -> ResidencyPlan {
    plan_residency(graph, targets, &devices(count), options).expect("a residency")
}

/// Two devices with no way to share, the first running `first` and the second `second`.
fn apart(first: Target, second: Target) -> TargetSet {
    set(&[(first, unshared()), (second, unshared())])
}

fn handoff(
    plan: &ResidencyPlan,
    targets: &TargetSet,
    from: DeviceId,
    to: DeviceId,
) -> Result<StagedProgram, StagedCompileError> {
    compile_handoff(plan, from, to, capacity(), targets, &options())
}

/// The refusal [`compile_handoff`] gave, which must be a [`HandoffError`].
fn refusal(result: Result<StagedProgram, StagedCompileError>) -> HandoffError {
    match result {
        Ok(program) => panic!(
            "expected a refusal, got a program of {} transfer(s)",
            program.transfers().len()
        ),
        Err(StagedCompileError::Handoff(error)) => *error,
        Err(other) => panic!("expected a handoff refusal, got {other}"),
    }
}

/// The names of the states the program's transfers carry, in transfer order: the states its second stage writes.
fn written_states(program: &StagedProgram) -> Vec<String> {
    let (_, _, reader) = program.stages().nth(1).expect("two stages");
    let graph = reader.graph();
    graph
        .state_pairs()
        .map(|pair| graph.meta(pair.input).name().unwrap().into_owned())
        .collect()
}

/// The bits of every element of `tensor`, in row-major order.
fn words(tensor: &HostTensor) -> Vec<u32> {
    match tensor.dtype() {
        DType::F32 => tensor
            .as_f32()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect(),
        DType::BF16 | DType::F16 => tensor
            .as_half()
            .unwrap()
            .iter()
            .map(|&v| u32::from(v))
            .collect(),
        other => panic!("no fixture state is {other}"),
    }
}

/// A tensor of `aval` with distinct nonzero elements seeded by `seed`.
fn noise(aval: &TensorType, seed: u64) -> HostTensor {
    let shape = aval.shape.clone();
    let values = fill(shape.iter().product(), seed);
    match aval.dtype {
        DType::F32 => HostTensor::f32(shape, values),
        DType::BF16 => HostTensor::bf16(
            shape,
            values.iter().map(|v| (v.to_bits() >> 16) as u16).collect(),
        ),
        DType::F16 => HostTensor::f16(shape, values.into_iter().map(f32_to_f16).collect()),
        other => panic!("no fixture state is {other}"),
    }
}

/// Every state of `plan` as device `device` holds it, in its home's stored form, with contents of its own.
fn held(plan: &ResidencyPlan, device: DeviceId, seed: u64) -> BTreeMap<String, HostTensor> {
    plan.states()
        .iter()
        .enumerate()
        .map(|(index, state)| {
            let home = plan.home_on(&state.name, device).unwrap();
            let tensor = noise(&home.stored.aval, seed + index as u64);
            (state.name.clone(), tensor)
        })
        .collect()
}

/// What the reading device must hold after the run: `before`, with each selected row of each moved state
/// replaced by the same row of `source`. Within a row, an element inside the state's declared extents is the
/// source's, widened where the reader stores f32 and the writer a half; one past them is zero.
fn expected(
    plan: &ResidencyPlan,
    moved: &[String],
    source: &BTreeMap<String, HostTensor>,
    before: &BTreeMap<String, HostTensor>,
    selections: &[&Selection],
) -> BTreeMap<String, Vec<u32>> {
    let mut out: BTreeMap<String, Vec<u32>> = before
        .iter()
        .map(|(name, tensor)| (name.clone(), words(tensor)))
        .collect();
    for state in plan.states().iter().filter(|s| moved.contains(&s.name)) {
        let (from, to) = (&source[&state.name], &before[&state.name]);
        let index = if state.role == (StateRole::Positional { axis: 0 }) {
            HandoffIndex::PoolSlots
        } else {
            HandoffIndex::Rows
        };
        let selection = selections.iter().find(|s| s.index == index).unwrap();
        let (from_words, from_row) = (words(from), &from.shape()[1..]);
        let (to_row, declared) = (&to.shape()[1..], &state.declared.shape[1..]);
        let (from_len, to_len): (usize, usize) =
            (from_row.iter().product(), to_row.iter().product());
        let converted = out.get_mut(&state.name).unwrap();
        for &row in selection.selected {
            for element in 0..to_len {
                let (mut rest, mut offset, mut stride, mut inside) = (element, 0, 1, true);
                for axis in (0..to_row.len()).rev() {
                    let at = rest % to_row[axis];
                    rest /= to_row[axis];
                    inside &= at < declared[axis];
                    offset += at * stride;
                    stride *= from_row[axis];
                }
                converted[row * to_len + element] = if !inside {
                    0
                } else {
                    let word = from_words[row * from_len + offset];
                    match (from.dtype(), to.dtype()) {
                        (a, b) if a == b => word,
                        (DType::F16, DType::F32) => f16_to_f32(word as u16).to_bits(),
                        (DType::BF16, DType::F32) => bf16_to_f32(word as u16).to_bits(),
                        (a, b) => panic!("no exact conversion {a} to {b}"),
                    }
                };
            }
        }
    }
    out
}

/// One run of `program` on the oracle: the first stage over the writer's states, the second over the reader's,
/// each binding its index words and the values the first stage exported. Returns every state the second stage
/// commits, and checks the first stage leaves every state it reads unchanged.
fn run(
    program: &StagedProgram,
    writer: &BTreeMap<String, HostTensor>,
    reader: &BTreeMap<String, HostTensor>,
    selections: &[&Selection],
) -> BTreeMap<String, HostTensor> {
    let mut slots: HashMap<SlotKey, HostTensor> = HashMap::new();
    for selection in selections {
        let bound = |words: Vec<i32>| HostTensor::i32(vec![words.len()], words);
        slots.insert(selection.index.read_key(), bound(selection.read_words()));
        slots.insert(selection.index.write_key(), bound(selection.write_words()));
    }
    let mut written = BTreeMap::new();
    for (stage, ((_, _, compiled), states)) in program.stages().zip([writer, reader]).enumerate() {
        let graph = compiled.graph();
        let inputs: HashMap<_, _> = graph
            .inputs()
            .iter()
            .map(|&id| {
                let meta = graph.meta(id);
                let tensor = match meta.storage {
                    Storage::State => states[meta.name().unwrap().as_ref()].clone(),
                    Storage::Slot(_) => {
                        let key = meta.slot_key().unwrap();
                        slots
                            .get(key)
                            .unwrap_or_else(|| panic!("stage {stage}: {key:?} is unbound"))
                            .clone()
                    }
                    Storage::Computed(payload) => payload.tensor().unwrap(),
                    other => panic!("stage {stage} reads a {other:?} input"),
                };
                (id, Value::from(tensor))
            })
            .collect();
        let result = eval(graph, &inputs, EvalOptions::default().keep_environment())
            .unwrap_or_else(|error| panic!("stage {stage} did not evaluate: {error}"));
        let environment = result.environment.unwrap();
        for export in graph.exports() {
            let value = environment[export.value].as_ref().unwrap();
            slots.insert(export.id.slot_key(), value.as_host().unwrap().clone());
        }
        for (pair, next) in graph.state_pairs().zip(result.state) {
            let name = graph.meta(pair.input).name().unwrap().into_owned();
            let next = next.as_host().unwrap().clone();
            if stage == 0 {
                assert!(
                    words(&next) == words(&states[&name]),
                    "the writer's stage changed {name}"
                );
            } else {
                written.insert(name, next);
            }
        }
    }
    written
}

/// Run the handoff of `program` and compare every element of every state the reading device holds with
/// [`expected`].
fn assert_moves_exactly_the_selected_rows(
    plan: &ResidencyPlan,
    program: &StagedProgram,
    from: DeviceId,
    to: DeviceId,
) {
    let writer = held(plan, from, 100);
    let reader = held(plan, to, 200);
    let selections = [&SEQUENCES, &SLOTS];
    let moved = written_states(program);
    let written = run(program, &writer, &reader, &selections);
    let expected = expected(plan, &moved, &writer, &reader, &selections);
    for (name, before) in &reader {
        let after = words(written.get(name).unwrap_or(before));
        let want = &expected[name];
        assert_eq!(after.len(), want.len(), "{name}");
        if let Some(at) = (0..want.len()).find(|&i| after[i] != want[i]) {
            let row = want.len() / before.shape()[0];
            panic!(
                "{from:?} to {to:?}: {name} differs first at row {}, element {} of the row: {:#x}, \
                 expected {:#x}",
                at / row,
                at % row,
                after[at],
                want[at]
            );
        }
    }
}

/// One transfer per moved state, stage 0 to stage 1, each carrying the entry's count of the state's rows in the
/// writer's planned row bytes, over the route and cost the plan states for that copy. Only the reader's stage
/// commits state.
fn assert_transfers_follow_the_plan(
    plan: &ResidencyPlan,
    program: &StagedProgram,
    from: DeviceId,
    to: DeviceId,
) {
    let stages: Vec<DeviceId> = program.stages().map(|(_, device, _)| device).collect();
    assert_eq!(stages, [from, to]);
    assert!(program.links().is_empty());
    let moved = written_states(program);
    assert_eq!(program.transfers().len(), moved.len());
    for (name, transfer) in moved.iter().zip(program.transfers()) {
        let source = plan.home_on(name, from).unwrap();
        let destination = plan.home_on(name, to).unwrap();
        let planned = plan
            .handoffs()
            .iter()
            .find(|h| h.from == source.id && h.to == destination.id)
            .unwrap_or_else(|| panic!("the plan states no handoff of {name}"));
        let selection = if name == "pool" { &SLOTS } else { &SEQUENCES };
        assert_eq!((transfer.from.0, transfer.to.0), (0, 1), "{name}");
        assert_eq!(transfer.aval.shape[0], selection.count(), "{name}");
        assert_eq!(
            transfer.aval.shape[1..],
            source.stored.aval.shape[1..],
            "{name}"
        );
        assert_eq!(
            transfer.bytes,
            selection.count() as u64 * planned.row_bytes,
            "{name}"
        );
    }
    let (_, _, writer) = program.stages().next().unwrap();
    assert!(writer.state_commit().copies.is_empty());
    assert!(writer.state_commit().inplace.is_empty());
    let (_, _, reader) = program.stages().nth(1).unwrap();
    assert!(reader.state_commit().copies.is_empty());
    assert_eq!(reader.state_commit().inplace.len(), moved.len());
}

/// SC-001: between two devices that share nothing, a handoff of a contiguous cache, a paged pool and a
/// recurrent state is two stages with one transfer per state, each of the selected rows' planned bytes, and a
/// run writes exactly the selected rows and slots of the reader's states: padding entries write nothing and
/// every other element keeps its value.
/// Mutation: in `handoff_graph`, gather `read + 1` instead of `read`.
#[test]
fn a_staged_handoff_writes_exactly_the_selected_rows_of_every_state() {
    let targets = apart(plain(), plain());
    let plan = planned(&step_graph(DType::F32), &targets, 2, &options());
    let program = handoff(&plan, &targets, A, B).expect("a handoff program");
    assert_eq!(written_states(&program), ["kv.k", "kv.v", "pool", "mix"]);
    assert_transfers_follow_the_plan(&plan, &program, A, B);
    assert!(
        program
            .transfers()
            .iter()
            .all(|t| t.route == Route::HostStaged),
        "the devices copy nothing to one another"
    );
    for index in [HandoffIndex::Rows, HandoffIndex::PoolSlots] {
        assert!(program.takes_input(&index.read_key()), "{index:?}");
        assert!(program.takes_input(&index.write_key()), "{index:?}");
    }
    assert_moves_exactly_the_selected_rows(&plan, &program, A, B);
}

/// Where the set's devices copy to one another, the transfers take the peer route the plan states.
#[test]
fn a_handoff_between_peers_takes_the_peer_route() {
    let targets = apart(plain(), plain()).with_peer_group(&[A, B]);
    let plan = planned(&step_graph(DType::F32), &targets, 2, &options());
    let program = handoff(&plan, &targets, A, B).unwrap();
    assert_transfers_follow_the_plan(&plan, &program, A, B);
    assert!(program.transfers().iter().all(|t| t.route == Route::Peer));
}

/// A transfer is costed between the two devices that run it: through a home two devices share, the hops are the
/// running device's staging cost and not the cost of the device the plan's handoff names the home by.
#[test]
fn a_transfer_is_costed_between_the_devices_that_run_it() {
    let staging = |topology: MemoryTopology, latency| MemoryTopology {
        staging: link(latency, 1_000_000_000),
        ..topology
    };
    let targets = set(&[
        (plain(), staging(exporter(), 1)),
        (plain(), staging(importer(), 2)),
        (plain(), staging(memory(MemoryDomain::Local, &[], &[]), 3)),
    ]);
    let plan = planned(&step_graph(DType::F32), &targets, 3, &options());
    assert_eq!(
        plan.home_on("mix", A).unwrap().id,
        plan.home_on("mix", B).unwrap().id
    );
    let program = handoff(&plan, &targets, B, C).unwrap();
    for transfer in program.transfers() {
        assert_eq!(
            transfer.cost.hops(),
            [link(2, 1_000_000_000), link(3, 1_000_000_000)]
        );
    }
}

/// A staged transfer costs its planned bytes over every hop of its route: the sum of each hop's latency plus
/// the transfer's bytes over its bandwidth, after the host's wait for the producer. The compiled program's
/// `Transfer` states the route and the cost of a copy; the plan's `Handoff` states neither (ADR-0118 decision
/// 6).
/// Mutation: in `Transfer`'s construction, cost the logical bytes instead of `bytes`; the seconds go red.
#[test]
fn a_staged_transfer_costs_the_planned_bytes_over_every_hop() {
    let staging = |latency, bandwidth, wait| MemoryTopology {
        staging: link(latency, bandwidth),
        completion_wait_ns: Queried::Known(wait),
        ..memory(MemoryDomain::Local, &[], &[])
    };
    let targets = set(&[
        (plain(), staging(500, 1_000_000_000, 900)),
        (camping(), staging(700, 2_000_000_000, 1_100_000)),
    ]);
    let plan = planned(&step_graph(DType::F32), &targets, 2, &options());
    let program = handoff(&plan, &targets, A, B).unwrap();
    assert!(!program.transfers().is_empty());
    for transfer in program.transfers() {
        let bytes = transfer.bytes as f64;
        let seconds = transfer
            .cost
            .seconds(transfer.bytes)
            .expect("both hops and the wait measured");
        let expected = 9e-7 + (5e-7 + bytes / 1e9) + (7e-7 + bytes / 2e9);
        assert!(
            (seconds - expected).abs() < 1e-12,
            "{seconds} != {expected}"
        );
    }
}

/// SC-002: where one home stores a cache one position past its capacity and the other does not, the reader's
/// stage holds the conversion as equations (a zero fill, or a slice) and the run equals the oracle's expected
/// states element for element, in both directions, for f32 and two-byte caches.
/// Mutation: in `convert`, reshape the transferred rows into the reader's form by element count instead of
/// converting them.
#[test]
fn homes_with_different_extents_are_converted_by_equations_of_the_reading_stage() {
    let targets = apart(plain(), camping());
    for dtype in [DType::F32, DType::BF16] {
        let plan = planned(&step_graph(dtype), &targets, 2, &options());
        let extent = |device| plan.home_on("kv.k", device).unwrap().stored.aval.shape[2];
        assert_eq!((extent(A), extent(B)), (CAPACITY, CAPACITY + 1), "{dtype}");
        for (from, to) in [(A, B), (B, A)] {
            let program = handoff(&plan, &targets, from, to)
                .unwrap_or_else(|error| panic!("{dtype} {from:?} to {to:?}: {error}"));
            assert_transfers_follow_the_plan(&plan, &program, from, to);
            assert_moves_exactly_the_selected_rows(&plan, &program, from, to);
            let (_, _, reader) = program.stages().nth(1).unwrap();
            let ops = |wanted: fn(&OpKind) -> bool| {
                reader
                    .graph()
                    .eqns()
                    .iter()
                    .filter(|e| wanted(&e.op))
                    .count()
            };
            let fills = ops(|op| matches!(op, OpKind::Concat { axis: 2 }));
            let drops = ops(|op| matches!(op, OpKind::Slice { axis: 2, .. }));
            // One conversion per cache: K and V.
            let wanted = if from == A { (2, 0) } else { (0, 2) };
            assert_eq!((fills, drops), wanted, "{dtype} {from:?} to {to:?}");
        }
    }
}

/// An Intel NPU lowering with one front-end rewrite, for what no shipped lowering does: it lowers every
/// equation, and counts the graphs it is asked to rewrite, which every compile for its device does first.
#[derive(Debug)]
struct Rewriting {
    rewrite: fn(&Graph) -> Result<Graph, EditError>,
    rewrites: Arc<AtomicUsize>,
}

impl NpuLowering for Rewriting {
    fn finalize_serialized(&self, _: &KernelChoice, _: &AieCaps) -> Result<(), Capability> {
        unreachable!("an Intel NPU serializes nothing")
    }

    fn tile_contraction(
        &self,
        _: [usize; 4],
        _: poot_kernelgen::AieMultiply,
        _: AieTargetId,
        _: &AieCaps,
    ) -> Result<poot_kernelgen::ContractionTiling, Capability> {
        unreachable!("an Intel NPU tiles nothing")
    }

    fn tile_serialized(
        &self,
        _: &poot_kernelgen::KernelRequest,
        _: &[poot_kernelgen::SerializedBinding],
        _: AieTargetId,
        _: &AieCaps,
    ) -> Result<Option<poot_kernelgen::AieRunTiling>, Capability> {
        unreachable!("an Intel NPU tiles nothing")
    }

    fn region_fits(
        &self,
        _: &Graph,
        _: &[Plan],
        _: &Region,
        _: AieTargetId,
        _: &AieCaps,
    ) -> Result<(), Capability> {
        unreachable!("an Intel NPU links no region")
    }

    fn narrow(&self, graph: &Graph, _: &VpuCaps) -> Result<Graph, EditError> {
        self.rewrites.fetch_add(1, AtomicOrdering::Relaxed);
        (self.rewrite)(graph)
    }

    fn form_native_ops(&self, graph: &Graph) -> Result<Graph, EditError> {
        Ok(graph.clone())
    }

    fn supports_eqn(&self, _: &Graph, _: &Eqn, _: &VpuCaps) -> Result<(), Capability> {
        Ok(())
    }

    fn check_region(&self, _: &Graph, _: &Region, _: &VpuCaps) -> Result<(), NpuRegionRefusal> {
        Ok(())
    }
}

/// The cast of `from` into `out`, an equation a rewrite adds.
fn cast(to: DType, from: ValueId, out: ValueId) -> Eqn {
    Eqn {
        op: OpKind::Cast { to },
        inputs: vec![Atom::Value(from)],
        out,
        layer: None,
    }
}

/// Stores the recurrent state `mix` as f16: the front-end rewrite that gives two devices homes of one state in
/// different dtypes.
fn stores_mix_as_f16(graph: &Graph) -> Result<Graph, EditError> {
    let Some(pair) = graph.state_pairs().find(|pair| {
        graph.meta(pair.input).name().as_deref() == Some("mix")
            && graph.aval(pair.input).dtype == DType::F32
    }) else {
        return Ok(graph.clone());
    };
    let shape = graph.aval(pair.input).shape.clone();
    let mut edit = graph.edit();
    let mut value = |dtype| {
        edit.values_mut().push(ValueMeta::new(
            TensorType::new(shape.clone(), dtype),
            Storage::Device,
            None,
        ))
    };
    let (widened, narrowed) = (value(DType::F32), value(DType::F16));
    edit.values_mut()[pair.input].aval.dtype = DType::F16;
    let mut eqns = vec![cast(DType::F32, pair.input, widened)];
    for eqn in graph.eqns() {
        let mut eqn = eqn.clone();
        for operand in &mut eqn.inputs {
            if *operand == Atom::Value(pair.input) {
                *operand = Atom::Value(widened);
            }
        }
        let writes = eqn.out == pair.output;
        eqns.push(eqn);
        if writes {
            eqns.push(cast(DType::F16, pair.output, narrowed));
        }
    }
    *edit.eqns_mut() = eqns;
    edit.remap_results(|id| if id == pair.output { narrowed } else { id });
    edit.commit()
}

/// Rounds every f32 row a gather reads to f16 and widens it back before anything sees it: a device that does
/// not move rows as they are.
fn rounds_gathered_rows(graph: &Graph) -> Result<Graph, EditError> {
    let mut edit = graph.edit();
    let mut eqns = Vec::new();
    let mut rounded = HashMap::new();
    for eqn in graph.eqns() {
        eqns.push(eqn.clone());
        let aval = graph.aval(eqn.out);
        if !matches!(eqn.op, OpKind::Gather { .. }) || aval.dtype != DType::F32 {
            continue;
        }
        let mut value = |dtype| {
            edit.values_mut().push(ValueMeta::new(
                TensorType::new(aval.shape.clone(), dtype),
                Storage::Device,
                None,
            ))
        };
        let (narrow, wide) = (value(DType::F16), value(DType::F32));
        eqns.push(cast(DType::F16, eqn.out, narrow));
        eqns.push(cast(DType::F32, narrow, wide));
        rounded.insert(eqn.out, wide);
    }
    *edit.eqns_mut() = eqns;
    edit.remap_results(|id| rounded.get(&id).copied().unwrap_or(id));
    edit.commit()
}

/// Device A an Intel NPU whose lowering rewrites a graph with `rewrite`, device B a GPU.
fn rewriting(
    rewrite: fn(&Graph) -> Result<Graph, EditError>,
) -> (TargetSet, CompileOptions, Arc<AtomicUsize>) {
    let npu = Target::Npu(NpuTarget::Vpu {
        target: VpuTargetId::Npu4,
        caps: VpuCaps {
            target: VpuTargetId::Npu4,
            compiler: Queried::Unknown,
            memory_budget_bytes: Queried::Known(GIB),
            narrowing: None,
            step_widths: poot_target::StepWidths::NONE,
        },
    });
    let rewrites = Arc::new(AtomicUsize::new(0));
    let lowering = Rewriting {
        rewrite,
        rewrites: Arc::clone(&rewrites),
    };
    let options = CompileOptions {
        npu: Some(NpuHandle::new(lowering)),
        ..options()
    };
    (apart(npu, plain()), options, rewrites)
}

/// SC-002, dtypes: rows an f16 home holds reach an f32 home through a cast in the reading stage, bit for bit;
/// the way back has no exact conversion and is refused, naming the state and both dtypes, before any stage is
/// compiled.
/// Mutation: make `converts_exactly` admit every pair; the f32 to f16 handoff returns a program.
#[test]
fn a_widening_conversion_is_a_cast_and_a_narrowing_one_is_refused_before_any_compile() {
    let (targets, options, rewrites) = rewriting(stores_mix_as_f16);
    let plan = planned(&step_graph(DType::F32), &targets, 2, &options);
    let dtype = |device| plan.home_on("mix", device).unwrap().stored.aval.dtype;
    assert_eq!((dtype(A), dtype(B)), (DType::F16, DType::F32));

    let widening = compile_handoff(&plan, A, B, capacity(), &targets, &options)
        .expect("f16 widens to f32 exactly");
    let (_, _, reader) = widening.stages().nth(1).unwrap();
    assert!(
        reader
            .graph()
            .eqns()
            .iter()
            .any(|e| e.op == (OpKind::Cast { to: DType::F32 })),
        "the conversion is an equation of the reading stage"
    );
    assert_moves_exactly_the_selected_rows(&plan, &widening, A, B);

    let asked = rewrites.load(AtomicOrdering::Relaxed);
    let refused = refusal(compile_handoff(&plan, B, A, capacity(), &targets, &options));
    assert!(
        matches!(
            &refused,
            HandoffError::InexactConversion { state, from: DType::F32, to: DType::F16 } if state == "mix"
        ),
        "{refused:?}"
    );
    assert_eq!(
        rewrites.load(AtomicOrdering::Relaxed),
        asked,
        "no stage was compiled for the NPU"
    );
}

/// A stage whose compile rounds the rows it moves is refused, naming the device, whatever its lowering is: the
/// program is not returned.
/// Mutation: drop the `InexactStage` check in `compile_handoff`; the rounding device returns a program.
#[test]
fn a_stage_whose_compile_rounds_the_moved_rows_is_refused() {
    let (targets, options, _) = rewriting(rounds_gathered_rows);
    let plan = planned(&step_graph(DType::F32), &targets, 2, &options);
    let refused = refusal(compile_handoff(&plan, A, B, capacity(), &targets, &options));
    assert!(
        matches!(
            refused,
            HandoffError::InexactStage { device, produced: NumericsProperty::Narrowing } if device == A
        ),
        "{refused:?}"
    );
}

/// SC-003: two devices whose every state has one home for both have nothing to move: the handoff between them,
/// either way, and from a device to itself, is `SharedHome`.
/// Mutation: in `moves`, drop `source.id != destination.id`; a program that copies a home onto itself is
/// returned.
#[test]
fn a_handoff_between_two_devices_of_shared_homes_is_refused() {
    let targets = set(&[(plain(), exporter()), (plain(), importer())]);
    let plan = planned(&step_graph(DType::F32), &targets, 2, &options());
    assert!(plan.handoffs().is_empty(), "every state has one home");
    for (from, to) in [(A, B), (B, A), (A, A)] {
        let refused = refusal(handoff(&plan, &targets, from, to));
        assert!(
            matches!(refused, HandoffError::SharedHome { from: f, to: t } if (f, t) == (from, to)),
            "{refused:?}"
        );
    }
}

/// Between two devices that share some states and not others, only the states with two homes move.
#[test]
fn a_handoff_moves_only_the_states_the_two_devices_hold_in_two_homes() {
    // One device can only store the caches as declared and the other only with one position more.
    let targets = set(&[(declining(), exporter()), (camping(), importer())]);
    let plan = planned(&step_graph(DType::F32), &targets, 2, &options());
    for (state, shared) in [
        ("kv.k", false),
        ("kv.v", false),
        ("pool", true),
        ("mix", true),
    ] {
        let home = |device| plan.home_on(state, device).unwrap().id;
        assert_eq!(home(A) == home(B), shared, "{state}");
    }
    let program = handoff(&plan, &targets, A, B).unwrap();
    assert_eq!(written_states(&program), ["kv.k", "kv.v"]);
    assert!(
        !program.takes_input(&HandoffIndex::PoolSlots.read_key()),
        "no pool moves, so the program takes no slot index"
    );
    assert_transfers_follow_the_plan(&plan, &program, A, B);
}

/// A block table is written by the host alone, which writes every copy of it: the plan states no copy of it
/// between its homes and no handoff moves it.
/// Mutation: set `host_written` to false for `StateRole::BlockTable`; the plan states its handoffs and the
/// program moves the table.
#[test]
fn a_host_written_block_table_is_never_handed_off() {
    let b = Builder::for_tests();
    let table = b
        .block_table_state(
            "kv.blocks",
            TensorType::new(vec![ROWS, 8], DType::I32),
            IndexRange::below(8).unwrap(),
        )
        .unwrap();
    let mix = b
        .state_input("mix", TensorType::f32(vec![ROWS, 8]), StateRole::Recurrent)
        .unwrap();
    let blocks = b.cast(table, DType::F32).unwrap();
    let next = b.binary(ElementwiseBinOp::Add, mix, blocks).unwrap();
    let graph = b
        .finish(Outputs::new(next).with_state(&[(table, table), (mix, next)]))
        .unwrap();
    let targets = apart(plain(), plain());
    let plan = planned(&graph, &targets, 2, &options());
    let table_homes = &plan.states()[0];
    assert_eq!(table_homes.homes.len(), 2, "each device holds a table");
    assert!(
        plan.handoffs()
            .iter()
            .all(|h| table_homes.homes.iter().all(|home| home.id != h.from)),
        "no copy runs between the table's homes"
    );
    let program = handoff(&plan, &targets, A, B).unwrap();
    assert_eq!(written_states(&program), ["mix"]);
}

/// Rows of each recurrent state in `rows`, one state per entry.
fn recurrent(rows: &[Vec<usize>]) -> Graph {
    let b = Builder::for_tests();
    let states: Vec<_> = rows
        .iter()
        .enumerate()
        .map(|(i, shape)| {
            b.state_input(
                &format!("r{i}"),
                TensorType::f32(shape.clone()),
                StateRole::Recurrent,
            )
            .unwrap()
        })
        .collect();
    let nexts: Vec<_> = states
        .iter()
        .map(|&state| {
            b.binary_scalar(ElementwiseBinOp::Add, state, Scalar::F32(1.0))
                .unwrap()
        })
        .collect();
    let pairs: Vec<_> = states.iter().copied().zip(nexts.iter().copied()).collect();
    b.finish(Outputs::new(nexts[0]).with_state(&pairs)).unwrap()
}

/// A state no index can select rows of, and two states whose rows one index cannot name, are refused by name.
/// Mutation: drop the extent comparison in `handoff_graph`; the second case compiles a program whose one read
/// index is declared over the first state's rows.
#[test]
fn a_state_without_a_shared_row_axis_is_refused() {
    let targets = apart(plain(), plain());
    let compiled = |graph: &Graph| {
        let plan = planned(graph, &targets, 2, &options());
        refusal(handoff(&plan, &targets, A, B))
    };
    let scalar = compiled(&recurrent(&[vec![]]));
    assert!(
        matches!(&scalar, HandoffError::NoRowAxis { state } if state == "r0"),
        "{scalar:?}"
    );
    let uneven = compiled(&recurrent(&[vec![4, 8], vec![6, 8]]));
    assert!(
        matches!(
            &uneven,
            HandoffError::IndexExtent { index: HandoffIndex::Rows, state, found: 6, expected: 4 }
                if state == "r1"
        ),
        "{uneven:?}"
    );
}

/// A handoff that moves a paged pool needs a slot count, and a device the plan gives no home is refused.
#[test]
fn a_missing_slot_count_and_a_device_without_homes_are_refused() {
    let targets = set(&[
        (plain(), unshared()),
        (plain(), unshared()),
        (plain(), unshared()),
    ]);
    let plan = planned(&step_graph(DType::F32), &targets, 2, &options());
    let rows_only = HandoffCapacity {
        pool_slots: None,
        ..capacity()
    };
    let refused = refusal(compile_handoff(
        &plan,
        A,
        B,
        rows_only,
        &targets,
        &options(),
    ));
    assert!(
        matches!(&refused, HandoffError::NoPoolSlotCapacity { state } if state == "pool"),
        "{refused:?}"
    );
    assert!(matches!(
        handoff(&plan, &targets, A, C),
        Err(StagedCompileError::NoStateHome { state, device: C }) if state == "kv.k"
    ));
}

/// F2 of the POOT-1275 review: the read index and the write map of a run are built from one list of row ids,
/// so row `i` of the transfer is read from and written to the same row. Padding reads the first id and writes
/// nothing. Mutation: build the write map from the ids in reverse; the words differ and the row goes red.
#[test]
fn the_read_words_and_the_write_map_of_a_run_name_the_same_rows() {
    let count = NonZeroUsize::new(5).unwrap();
    let rows = HandoffRows::new(HandoffIndex::PoolSlots, count, 16, &[7, 2, 11]).unwrap();
    assert_eq!(rows.index(), HandoffIndex::PoolSlots);
    assert_eq!(rows.read().shape(), [5]);
    let read: Vec<i32> = (0..5)
        .map(|i| rows.read().view().as_i32().expect("i32 words")[i])
        .collect();
    assert_eq!(read, [7, 2, 11, 7, 7], "padding reads the first row");
    assert_eq!(
        rows.write().as_slice(),
        [7, 2, 11, -1, -1],
        "padding writes nothing"
    );
    for (read, write) in read.iter().zip(rows.write().as_slice()) {
        assert!(
            *write == -1 || read == write,
            "{read} is written to {write}"
        );
    }
    let none = HandoffRows::new(HandoffIndex::Rows, count, 4, &[]).unwrap();
    assert_eq!(none.write().as_slice(), [-1; 5]);
}

/// A run names at most the entry's count of rows, each a row of the state and none twice.
#[test]
fn a_run_naming_too_many_rows_or_a_row_twice_or_outside_the_state_is_refused() {
    let count = NonZeroUsize::new(3).unwrap();
    let refused = |ids: &[usize]| HandoffRows::new(HandoffIndex::Rows, count, 8, ids).err();
    assert!(matches!(
        refused(&[0, 1, 2, 3]),
        Some(HandoffRowsError::TooMany {
            ids: 4,
            count: 3,
            ..
        })
    ));
    assert!(matches!(refused(&[8]), Some(HandoffRowsError::Rows(_))));
    assert!(matches!(refused(&[1, 1]), Some(HandoffRowsError::Rows(_))));
    assert!(refused(&[0, 7]).is_none());
}
