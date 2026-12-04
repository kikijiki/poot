//! POOT-1694: the prefill handoff's two directions and the split's memory admission, on the real Intel NPU.
//!
//! A handoff is a two-stage program over two devices' homes of a state. No coordinator runs both stages on an
//! NPU and another device yet, so each row compiles the handoff for the NPU beside a GPU description and runs
//! the NPU's stage by itself under the shared `Engine`: the stage that reads the NPU's home out, and the stage
//! that writes rows into it. Every state starts as random bits (NaNs with payloads, infinities, subnormals,
//! words FP16 would round or cannot hold), and every comparison is bit for bit. A first row sends such bits
//! through every move the handoff's lowering is built from.
//!
//! The range rows (POOT-1702) hold an f32 range of 4096 elements, which FP16 would round past 2048, to the same
//! rule: published through moves, and joined with such bits. A range published with nothing done to it compiles
//! to no equation and never reaches the NPU, so no row here claims anything about it.
//!
//! ```text
//! nix develop .#npu-intel -c cargo nextest run -p poot-npu --features vpu --test-threads=1
//! ```

#![cfg(feature = "vpu")]

mod vpu_common;

use std::num::NonZeroUsize;
use std::sync::Arc;

use poot_eval::test_support::StepFixture;
use poot_eval::test_support::weight_map_oracle::oracle_for;
use poot_executor::{Device, EntryId, ExecutableId, Executor, NoSync, StepInputs};
use poot_executor_parity::Fixture;
use poot_graph_ir::{
    Builder, ElementwiseBinOp, ForwardSlotMap, Graph, Outputs, Slot, StateRole, TensorType,
};
use poot_graph_plan::handoff::{HandoffCapacity, HandoffIndex, compile_handoff};
use poot_graph_plan::multi_device::{
    AccountingError, DeviceId, ResidencyPlanError, plan_residency,
};
use poot_graph_plan::staged::{StagedProgram, TargetSet};
use poot_graph_plan::{CompileLimits, CompileOptions, NpuTarget, Target};
use poot_quant::weights::WeightStore;
use poot_target::{Backend, DeviceCaps, MemoryDomain, MemoryTopology, Queried};
use poot_tensor::{DType, HostTensor};

use vpu_common::{Npu, npu};

/// The NPU's id in every split: the id an `Engine` built on its own runs its entries as.
const NPU: DeviceId = DeviceId(0);
const GPU: DeviceId = DeviceId(1);
/// The rows one handoff moves, padding included.
const MOVED: usize = 3;

/// One kind of state a handoff moves.
struct Case {
    name: &'static str,
    dtype: DType,
    shape: &'static [usize],
    role: StateRole,
}

impl Case {
    fn index(&self) -> HandoffIndex {
        match self.role {
            StateRole::Positional { axis: 0 } => HandoffIndex::PoolSlots,
            _ => HandoffIndex::Rows,
        }
    }

    fn rows(&self) -> usize {
        self.shape[0]
    }

    /// The bytes of one row of the state.
    fn row_bytes(&self) -> usize {
        self.shape[1..].iter().product::<usize>() * self.dtype.byte_size()
    }

    /// A decode step that writes the state: what the two devices home. A cache takes new entries at position
    /// zero of its position axis, a recurrent state adds a weight.
    fn step(&self) -> Graph {
        let b = Builder::for_tests();
        let aval = |shape: Vec<usize>| TensorType::new(shape, self.dtype);
        let state = b
            .state_input("s", aval(self.shape.to_vec()), self.role)
            .unwrap();
        let next = match self.role {
            StateRole::Positional { axis } => {
                let mut update = self.shape.to_vec();
                update[usize::from(axis)] = 1;
                let update = b.constant("update", aval(update)).unwrap();
                b.dynamic_update_slice(state, update, 0, usize::from(axis))
                    .unwrap()
            }
            _ => {
                let drive = b.constant("drive", aval(self.shape.to_vec())).unwrap();
                b.binary(ElementwiseBinOp::Add, state, drive).unwrap()
            }
        };
        b.finish(Outputs::new(next).with_state(&[(state, next)]))
            .unwrap()
    }
}

/// A contiguous KV cache, a paged KV pool and a recurrent matrix in f32, and a recurrent matrix in f16.
const CASES: [Case; 4] = [
    Case {
        name: "f32 KV cache",
        dtype: DType::F32,
        shape: &[4, 2, 64, 32],
        role: StateRole::Positional { axis: 2 },
    },
    Case {
        name: "f32 paged pool",
        dtype: DType::F32,
        shape: &[8, 16, 32],
        role: StateRole::Positional { axis: 0 },
    },
    Case {
        name: "f32 recurrent",
        dtype: DType::F32,
        shape: &[4, 128],
        role: StateRole::Recurrent,
    },
    Case {
        name: "f16 recurrent",
        dtype: DType::F16,
        shape: &[4, 128],
        role: StateRole::Recurrent,
    },
];

/// The NPU's own target and topology beside a GPU description on the same host.
fn split(npu: &Npu, npu_target: Target) -> TargetSet {
    let topology = npu.engine.device().memory_topology();
    let gpu = Target::Gpu {
        backend: Backend::Nvptx,
        caps: DeviceCaps {
            memory_budget_bytes: Some(1 << 30),
            ..DeviceCaps::ptx_default()
        },
    };
    let gpu_topology =
        MemoryTopology::unmeasured(MemoryDomain::Local).on_host_of(topology.host_memory_bytes);
    TargetSet::new(vec![(NPU, npu_target, topology), (GPU, gpu, gpu_topology)]).unwrap()
}

fn options(npu: &Npu) -> CompileOptions {
    npu.engine.compile_options(CompileLimits::STANDARD)
}

/// The handoff of `case`'s state from `from` to `to`, and the NPU's stage of it as a program of its own.
fn npu_stage(npu: &Npu, case: &Case, from: DeviceId, to: DeviceId) -> (StagedProgram, Handoff) {
    let targets = split(npu, npu.engine.device().target());
    let options = options(npu);
    let plan = plan_residency(&case.step(), &targets, &[NPU, GPU], &options)
        .unwrap_or_else(|error| panic!("{}: {error}", case.name));
    assert_eq!(
        plan.home_on("s", NPU).unwrap().stored.aval.shape,
        case.shape,
        "{}: the NPU stores the state as declared",
        case.name
    );
    let count = NonZeroUsize::new(MOVED).unwrap();
    let capacity = HandoffCapacity {
        rows: count,
        pool_slots: Some(count),
    };
    let program = compile_handoff(&plan, from, to, capacity, &targets, &options)
        .unwrap_or_else(|error| panic!("{} {from:?} to {to:?}: {error}", case.name));
    let transfer = &program.transfers()[0];
    assert_eq!(program.transfers().len(), 1);
    let handoff = Handoff {
        boundary: transfer.id.slot_key(),
        index: case.index(),
    };
    let stage = if from == NPU { 0 } else { 1 };
    let (_, device, compiled) = program.into_parts().stages.swap_remove(stage);
    assert_eq!(device, NPU);
    (StagedProgram::single(compiled, NPU), handoff)
}

/// What the NPU's stage of a handoff is bound by.
struct Handoff {
    boundary: poot_graph_ir::SlotKey,
    index: HandoffIndex,
}

/// `program` loaded on the NPU with its state `s` holding `state`.
fn load(
    npu: &mut Npu,
    case: &Case,
    program: &StagedProgram,
    state: &[u8],
) -> (ExecutableId, EntryId) {
    let store = WeightStore::builder().build();
    let exe = npu
        .engine
        .load_weights(
            Arc::new(store),
            Arc::new(poot_weights::WeightMap::default()),
            None,
        )
        .unwrap();
    let entry = npu
        .engine
        .add_entry(exe, program)
        .unwrap_or_else(|error| panic!("{}: {error}", case.name));
    for (row, bytes) in state.chunks_exact(case.row_bytes()).enumerate() {
        let values = tensor(case.dtype, &case.shape[1..], bytes);
        npu.engine
            .write_state_range(exe, "s", row, 0, values.view())
            .unwrap();
    }
    (exe, entry)
}

/// A tensor of `dtype` and `shape` holding exactly `bytes`.
fn tensor(dtype: DType, shape: &[usize], bytes: &[u8]) -> HostTensor {
    match dtype {
        DType::F32 => HostTensor::f32(
            shape.to_vec(),
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&word| f32::from_le_bytes(word))
                .collect(),
        ),
        DType::F16 => HostTensor::f16(
            shape.to_vec(),
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&word| u16::from_le_bytes(word))
                .collect(),
        ),
        other => panic!("no row holds {other}"),
    }
}

/// `len` bytes of floats of `dtype`: pseudo-random bits, and at every seventh element a word chosen to break a
/// copy that is not one: a quiet NaN with a payload, both infinities, a subnormal, the largest finite value,
/// minus zero, and values f16 cannot hold or would round.
fn bits(dtype: DType, len: usize, seed: u64) -> Vec<u8> {
    const SPECIAL_F32: [u32; 8] = [
        0x7fc0_0001,
        0x7f80_0000,
        0xff80_0000,
        0x0000_0001,
        0x7f7f_ffff,
        0x8000_0000,
        0x4780_0000,
        0x3f80_0001,
    ];
    const SPECIAL_F16: [u16; 8] = [
        0x7e01, 0x7c00, 0xfc00, 0x0001, 0x7bff, 0x8000, 0x0400, 0x3c01,
    ];
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut random = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 24) as u32
    };
    let width = dtype.byte_size();
    (0..len / width)
        .flat_map(|element| {
            let special = (element % 7 == 3).then_some(element / 7 % SPECIAL_F32.len());
            let word = match (dtype, special) {
                (DType::F32, Some(at)) => SPECIAL_F32[at],
                (_, Some(at)) => u32::from(SPECIAL_F16[at]),
                (_, None) => random(),
            };
            word.to_le_bytes()[..width].to_vec()
        })
        .collect()
}

/// The first element at which `got` and `want` differ in any bit.
#[track_caller]
fn assert_same_bits(what: &str, dtype: DType, got: &[u8], want: &[u8]) {
    assert_eq!(got.len(), want.len(), "{what}: byte length");
    let width = dtype.byte_size();
    let differing = got
        .chunks_exact(width)
        .zip(want.chunks_exact(width))
        .enumerate()
        .filter(|(_, (got, want))| got != want)
        .collect::<Vec<_>>();
    if let Some(&(element, (got, want))) = differing.first() {
        let word = |bytes: &[u8]| {
            let mut wide = [0u8; 4];
            wide[..width].copy_from_slice(bytes);
            u32::from_le_bytes(wide)
        };
        panic!(
            "{what}: {} elements differ; element {element} is {:#010x} on the NPU and {:#010x} in the source",
            differing.len(),
            word(got),
            word(want)
        );
    }
}

/// Every move the lowering carries as I32 words moves f32 bit for bit on the NPU: a gather, a row write at a
/// literal index, a transpose, a reshape, a slice, a concat and a broadcast, chained, under the device's own
/// narrowing contract, over random bits and over new ones on a second replay. The oracle is the CPU evaluation.
///
/// Mutation: leave the elem overrides out of `plan_vpu_region`; the graph declares FP32 tensors, which the
/// range guard then counts as converted and refuses these bits in. With the guard off too (`converts: false` in
/// `VpuDevice::load_kernel`), the elements come back as the vendor compiler's FP16 left them.
#[test]
fn every_f32_move_returns_its_source_bits_on_the_npu() {
    let Some(mut npu) = npu() else { return };
    let target = npu.engine.device().target();
    let b = Builder::for_tests();
    let f32 = |shape: &[usize]| TensorType::new(shape.to_vec(), DType::F32);
    let slot = |name: &str, aval| b.slot_named(Slot::Activation, name, aval).unwrap();
    let table = slot("table", f32(&[16, 48]));
    let row = slot("row", f32(&[1, 48]));
    let ids = slot("ids", TensorType::new(vec![6], DType::I32));
    let gathered = b.gather(table, 0, ids).unwrap();
    let written = b.dynamic_update_slice(gathered, row, 1, 0).unwrap();
    let turned = b.transpose(written, vec![1, 0]).unwrap();
    let folded = b.reshape(turned, vec![16, 18]).unwrap();
    let cut = b.slice(folded, 0, 3, 11).unwrap();
    let cut = b.reshape(cut, vec![3, 48]).unwrap();
    let joined = b.concat(0, &[cut, row]).unwrap();
    let joined = b.reshape(joined, vec![1, 4, 48]).unwrap();
    let out = b.broadcast(joined, vec![2, 4, 48]).unwrap();
    let graph = b.finish(out).unwrap();
    let steps: Vec<Vec<StepFixture>> = [[3, 1, 1, 15, 0, 7], [2, 9, 14, 4, 8, 8]]
        .iter()
        .enumerate()
        .map(|(step, ids)| {
            let words = |name: &str, shape: &[usize], seed: u64| StepFixture {
                key: vpu_common::slot_key(name),
                tensor: tensor(
                    DType::F32,
                    shape,
                    &bits(DType::F32, 4 * shape.iter().product::<usize>(), seed),
                ),
            };
            vec![
                words("table", &[16, 48], 21 + step as u64),
                words("row", &[1, 48], 31 + step as u64),
                StepFixture {
                    key: vpu_common::slot_key("ids"),
                    tensor: HostTensor::i32(vec![6], ids.to_vec()),
                },
            ]
        })
        .collect();
    let fixture = Fixture {
        name: "f32_moves",
        graph,
        store: WeightStore::builder().build(),
        steps,
    };
    let outputs = poot_executor_parity::run_outputs(&mut npu.engine, target, &fixture)
        .unwrap_or_else(|error| panic!("{}: {error}", fixture.name));
    let mut oracle = oracle_for(&fixture.graph, &fixture.store);
    for (step, (inputs, output)) in fixture.steps.iter().zip(&outputs).enumerate() {
        let want = oracle(inputs);
        assert_eq!(output.shape(), want.shape(), "step {step}");
        assert_same_bits(
            &format!("{} step {step}", fixture.name),
            DType::F32,
            output.view().bytes(),
            want.view().bytes(),
        );
    }
}

/// The elements of the range rows: past 2048, FP16 no longer holds every integer.
const RANGE: usize = 4096;

/// `graph`, which publishes an f32 value built from a range, run on the NPU over `steps` and compared with the CPU
/// evaluation bit for bit.
fn assert_exact_f32_on_the_npu(name: &'static str, graph: Graph, steps: Vec<Vec<StepFixture>>) {
    let Some(mut npu) = npu() else { return };
    let target = npu.engine.device().target();
    let fixture = Fixture {
        name,
        graph,
        store: WeightStore::builder().build(),
        steps,
    };
    let outputs = poot_executor_parity::run_outputs(&mut npu.engine, target, &fixture)
        .unwrap_or_else(|error| panic!("{}: {error}", fixture.name));
    let mut oracle = oracle_for(&fixture.graph, &fixture.store);
    assert_eq!(outputs.len(), fixture.steps.len());
    for (step, (inputs, output)) in fixture.steps.iter().zip(&outputs).enumerate() {
        let want = oracle(inputs);
        assert_eq!(output.shape(), want.shape(), "step {step}");
        assert_same_bits(
            &format!("{} step {step}", fixture.name),
            DType::F32,
            output.view().bytes(),
            want.view().bytes(),
        );
    }
}

/// An f32 range the graph reshapes and transposes before publishing it is only moved: it crosses the device as
/// words and comes back bit for bit.
///
/// Mutation: in `front_end` (poot-graph-plan) run no `fold_iota` before the narrowing; the range is converted to
/// FP16 and back, and 1024 of its elements differ.
#[test]
fn an_f32_range_the_graph_only_moves_is_exact_on_the_npu() {
    let b = Builder::for_tests();
    let range = b.iota(RANGE).unwrap();
    let folded = b.reshape(range, vec![64, 64]).unwrap();
    let out = b.transpose(folded, vec![1, 0]).unwrap();
    let graph = b.finish(out).unwrap();
    assert_exact_f32_on_the_npu("moved_range", graph, vec![Vec::new(), Vec::new()]);
}

/// F32 data a concat joins with a range is still only moved: random bits come back as they went in, on a second
/// replay over new ones too.
///
/// Mutation: in `front_end` (poot-graph-plan) run no `fold_iota` before the narrowing; the data is narrowed with
/// the range, and its NaN is refused as an input outside the narrowing contract's range.
#[test]
fn f32_data_joined_with_a_range_keeps_every_bit_on_the_npu() {
    let b = Builder::for_tests();
    let aval = TensorType::new(vec![RANGE], DType::F32);
    let data = b.slot_named(Slot::Activation, "data", aval).unwrap();
    let range = b.iota(RANGE).unwrap();
    let out = b.concat(0, &[data, range]).unwrap();
    let graph = b.finish(out).unwrap();
    let steps = [41, 42]
        .into_iter()
        .map(|seed| {
            vec![StepFixture {
                key: vpu_common::slot_key("data"),
                tensor: tensor(DType::F32, &[RANGE], &bits(DType::F32, 4 * RANGE, seed)),
            }]
        })
        .collect();
    assert_exact_f32_on_the_npu("joined_range", graph, steps);
}

/// Planning a split of the Intel NPU and a GPU succeeds against the budget the NPU's driver states: the total
/// of the host memory its buffers come from, which on this machine is what the host calls `MemTotal`. The
/// residency plan admits both devices' homes against it, and so do both handoff programs. With the budget
/// unknown the same plan is refused naming the NPU, and a budget below the NPU's homes refuses them, so the
/// figure is the one admission reads.
///
/// Mutation: make `VpuDevice::open_with` record `Queried::Unknown`; the plan is refused as `UnknownBudget`.
#[test]
fn an_intel_npu_and_gpu_split_is_planned_against_the_measured_budget() {
    let Some(npu) = npu() else { return };
    let target = npu.engine.device().target();
    let Target::Npu(NpuTarget::Vpu { target: part, caps }) = target else {
        panic!("the NPU device plans for a Vpu target");
    };
    let case = &CASES[0];
    let options = options(&npu);
    let plan = plan_residency(&case.step(), &split(&npu, target), &[NPU, GPU], &options)
        .unwrap_or_else(|error| panic!("the split is planned: {error}"));
    assert_ne!(
        plan.home_on("s", NPU).unwrap().id,
        plan.home_on("s", GPU).unwrap().id,
        "each device homes the state"
    );
    for (from, to) in [(NPU, GPU), (GPU, NPU)] {
        npu_stage(&npu, case, from, to);
    }

    let host = npu.engine.device().memory_topology().host_memory_bytes;
    eprintln!(
        "Intel NPU budget {:?}, host memory {host:?}",
        caps.memory_budget_bytes
    );
    assert_eq!(caps.memory_budget_bytes, host);

    let with_budget = |memory_budget_bytes| {
        let target = Target::Npu(NpuTarget::Vpu {
            target: part,
            caps: poot_target::VpuCaps {
                memory_budget_bytes,
                ..caps
            },
        });
        plan_residency(&case.step(), &split(&npu, target), &[NPU, GPU], &options).map(|_| ())
    };
    assert!(matches!(
        with_budget(Queried::Unknown),
        Err(ResidencyPlanError::UnknownBudget(NPU))
    ));
    let refused = with_budget(Queried::Known(1024)).expect_err("1 KiB holds no state");
    assert!(
        matches!(
            refused,
            ResidencyPlanError::Capacity(AccountingError::DeviceCapacityExceeded { .. })
        ),
        "{refused}"
    );
}

/// The stage of a handoff that reads the NPU's home out returns the rows named, bit for bit, for every kind of
/// state, over two replays with different row indices.
///
/// Mutation: make `moved_values` return the empty set; `compile_handoff` refuses the f32 states as
/// `InexactStage`.
#[test]
fn a_handoff_out_of_the_npu_returns_the_source_rows_bit_for_bit() {
    let Some(mut npu) = npu() else { return };
    for (seed, case) in CASES.iter().enumerate() {
        let (program, handoff) = npu_stage(&npu, case, NPU, GPU);
        let state = bits(case.dtype, case.rows() * case.row_bytes(), seed as u64 + 1);
        let (exe, entry) = load(&mut npu, case, &program, &state);
        for (step, read) in [[3, 1, 1], [0, 2, 3]].iter().enumerate() {
            let indices = HostTensor::i32(vec![MOVED], read.to_vec());
            let mut inputs = StepInputs::new();
            inputs.push(handoff.index.read_key(), indices.shape(), indices.view());
            let rows = npu
                .engine
                .step(exe, entry, &inputs, &mut NoSync)
                .unwrap_or_else(|error| panic!("{}: {error}", case.name))
                .to_host()
                .unwrap();
            let want: Vec<u8> = read
                .iter()
                .flat_map(|&row| {
                    let at = row as usize * case.row_bytes();
                    state[at..at + case.row_bytes()].to_vec()
                })
                .collect();
            assert_eq!(rows.dtype(), case.dtype);
            assert_same_bits(
                &format!("{} step {step}", case.name),
                case.dtype,
                rows.view().bytes(),
                &want,
            );
        }
        npu.engine.unload(exe).unwrap();
    }
}

/// The stage of a handoff that writes into the NPU's home leaves the whole state as the source rows say, bit for
/// bit: each named row holds the transferred row, and every other row keeps its bits, a padding entry writing
/// nothing. Three replays write over what the one before left: one padding entry, then another in the middle,
/// then nothing but padding.
///
/// Mutation: in `lower_scatter_update`, take one row less as the scratch slot; a padding row is written over
/// the state's last row.
#[test]
fn a_handoff_into_the_npu_writes_the_source_rows_bit_for_bit() {
    let Some(mut npu) = npu() else { return };
    for (seed, case) in CASES.iter().enumerate() {
        let (program, handoff) = npu_stage(&npu, case, GPU, NPU);
        let mut want = bits(case.dtype, case.rows() * case.row_bytes(), seed as u64 + 11);
        let (exe, entry) = load(&mut npu, case, &program, &want);
        let mut moved_shape = case.shape.to_vec();
        moved_shape[0] = MOVED;
        for (step, slots) in [[2, 0, -1], [-1, 3, 1], [-1, -1, -1]].iter().enumerate() {
            let source = bits(
                case.dtype,
                MOVED * case.row_bytes(),
                100 * (seed as u64 + 1) + step as u64,
            );
            let rows = tensor(case.dtype, &moved_shape, &source);
            let map = ForwardSlotMap::new(slots.to_vec(), case.rows()).unwrap();
            let mut inputs = StepInputs::new();
            inputs.push(handoff.boundary.clone(), rows.shape(), rows.view());
            inputs.push_write_map(handoff.index.write_key(), &map);
            let state = npu
                .engine
                .step(exe, entry, &inputs, &mut NoSync)
                .unwrap_or_else(|error| panic!("{}: {error}", case.name))
                .to_host()
                .unwrap();
            for (row, &slot) in source.chunks_exact(case.row_bytes()).zip(slots) {
                if slot >= 0 {
                    let at = slot as usize * case.row_bytes();
                    want[at..at + case.row_bytes()].copy_from_slice(row);
                }
            }
            assert_eq!(state.dtype(), case.dtype);
            assert_same_bits(
                &format!("{} step {step}", case.name),
                case.dtype,
                state.view().bytes(),
                &want,
            );
        }
        npu.engine.unload(exe).unwrap();
    }
}
