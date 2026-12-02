//! The recurrence scan composite on a device (POOT-634, POOT-1052): the contract every backend's
//! `scan_contract` test runs, both families, through the one contract path (`compile_staged`, `add_entry`,
//! `step`). Every output and carried-state element of the packed result is within tier 2 of the CPU oracle's
//! evaluation of the same graph (its decomposition), across consecutive steps whose carried state is the
//! previous step's committed `s_out`. Sequences of 64, 1024 and 4096 positions run in one launch and, stepped
//! in pieces, through the carried state; each is compared with the oracle and the two with each other. The
//! scan always launches once.
//!
//! Mutation (guards `poot-kernelgen`'s `scan.rs`, applied once with a fresh `POOT_KERNEL_CACHE_DIR`, observed
//! red, restored): drop the final-state publish; the continuation steps go red.
//!
//! - [`check_delta_rule_cases`], [`check_ssd_cases`], [`check_long_scans`]: the three contract rows.
//! - [`check_steps`]: consecutive windows of a scan through one entry, each step's packed result against the
//!   oracle's evaluation of the same graph (its decomposition), the carried state each side's own.
//! - [`streamed_in_pieces`]: a long scan stepped in short pieces through the entry's committed state, assembled into
//!   the one packed result a single launch over the whole sequence must equal.
//! - [`device_time_of_step`], [`timed_step`]: the [`DeviceTime`] a device reports for one scan step
//!   (POOT-1072), and that step's packed result.

use std::collections::HashMap;
use std::sync::Arc;

use poot_eval::{EvalOptions, eval};
use poot_executor::{DeviceTime, Executor, NoSync, StepInputs};
use poot_graph_ir::analysis::Tier2Class;
use poot_graph_ir::test_support::scan::{ScanFixture, ScanGraph};
use poot_graph_ir::{Graph, ValueId};
use poot_graph_plan::{CompileLimits, CompileOptions, Target};
use poot_quant::weights::WeightStore;
use poot_tensor::HostTensor;
use poot_weights::WeightMap;

use poot_test_util::assert_close_scaled;

/// The CPU oracle's evaluation of a graph over bound host tensors: its one output.
fn eval_oracle(graph: &Graph, values: &HashMap<ValueId, HostTensor>) -> HostTensor {
    let values = values
        .iter()
        .map(|(&id, t)| (id, poot_eval::Value::from(t.clone())))
        .collect();
    eval(graph, &values, EvalOptions::default())
        .unwrap_or_else(|e| panic!("oracle: {e}"))
        .output
        .into_host()
        .unwrap()
}

const OPTIONS: CompileOptions = CompileOptions::new(CompileLimits::STANDARD)
    .with_matmul_precision(poot_graph_ir::MatmulPrecision::Exact);

/// SC-003 (GDN): a padded tail (`L = 6, C = 4`), two chunks at a realistic head width (`L = 72, C = 64,
/// D = 128`) and a three-step continuation.
pub fn check_delta_rule_cases(exec: &mut dyn Executor, target: Target) {
    for (whole, piece, steps, label) in [
        (ScanFixture::delta_rule(3, 0, 8, 4), 6, 1, "tail L=6 C=4"),
        (
            ScanFixture::delta_rule(2, 0, 128, 64),
            72,
            1,
            "L=72 C=64 D=128",
        ),
        (
            ScanFixture::delta_rule(2, 0, 16, 4),
            4,
            3,
            "continuation 3x4",
        ),
    ] {
        check_steps(exec, target, whole, piece, steps, label);
    }
}

/// SC-003 (SSD): `L = 7, C = 4`, `L = 64, C = 16` at a Mamba2-shaped state, and a three-step continuation.
pub fn check_ssd_cases(exec: &mut dyn Executor, target: Target) {
    for (whole, piece, steps, label) in [
        (ScanFixture::ssd(3, 0, 8, 16, 4), 7, 1, "L=7 C=4"),
        (
            ScanFixture::ssd(2, 0, 64, 128, 16),
            64,
            1,
            "L=64 C=16 P=64 N=128",
        ),
        (ScanFixture::ssd(2, 0, 8, 16, 4), 4, 3, "continuation 3x4"),
    ] {
        check_steps(exec, target, whole, piece, steps, label);
    }
}

/// The lengths the card names: for each family and `L` in 64, 1024, 4096 the one-launch packed result agrees
/// with the oracle and with the same scan stepped in 16-position pieces whose carried state the entry commits
/// between steps.
pub fn check_long_scans(exec: &mut dyn Executor, target: Target) {
    for base in [
        ScanFixture::delta_rule(2, 0, 128, 64),
        ScanFixture::ssd(2, 0, 64, 128, 64),
    ] {
        for len in [64, 1024, 4096] {
            let label = format!("{:?} L={len}", base.family);
            let whole = check_steps(exec, target, base, len, 1, &label);
            let stepped = streamed_in_pieces(
                &mut *exec,
                target,
                ScanFixture { len, ..base },
                16,
                &format!("{label} pieces"),
            );
            assert_close_scaled(
                &whole[0],
                &stepped,
                numerics_class(target, &ScanFixture { len, ..base }).tolerance(),
                &format!("{label}: one launch against stepped pieces"),
            );
        }
    }
}

/// The scan `whole` stepped in pieces of `piece` positions through one entry of `target` and assembled into the one packed result a single step over the
/// whole sequence has: per head, the `y` rows of every piece then the last piece's state rows.  The pieces are not
/// compared with the oracle here: the caller compares the assembled result with the single launch's, which
/// [`check_steps`] has compared with the oracle.
pub fn streamed_in_pieces(
    exec: &mut dyn Executor,
    target: Target,
    whole: ScanFixture,
    piece: usize,
    label: &str,
) -> Vec<f32> {
    assert_eq!(whole.len % piece, 0, "{label}: whole pieces");
    let steps = whole.len / piece;
    let results = run_steps(exec, target, whole, piece, steps, label, Compare::No);
    let (width, rows) = (whole.width, whole.state_rows_of());
    let piece_stride = (piece + rows) * width;
    let mut packed = Vec::with_capacity(whole.heads * (whole.len + rows) * width);
    for head in 0..whole.heads {
        for result in &results {
            let at = head * piece_stride;
            packed.extend_from_slice(&result[at..at + piece * width]);
        }
        let last = results.last().expect("at least one piece");
        let at = head * piece_stride + piece * width;
        packed.extend_from_slice(&last[at..at + rows * width]);
    }
    packed
}

/// Step `steps` consecutive windows of `piece` positions of `whole` through one entry of `target`, comparing
/// each step's packed result with the oracle's, whose carried state is the oracle's own previous `s_out`. The
/// device's state starts at the contract's zero, so the oracle's does too. Returns the device's packed
/// results, one per step.
pub(crate) fn check_steps(
    exec: &mut dyn Executor,
    target: Target,
    whole: ScanFixture,
    piece: usize,
    steps: usize,
    label: &str,
) -> Vec<Vec<f32>> {
    run_steps(exec, target, whole, piece, steps, label, Compare::Oracle)
}

/// Whether [`run_steps`] holds each step to the oracle.
#[derive(Clone, Copy)]
enum Compare {
    Oracle,
    No,
}

fn run_steps(
    exec: &mut dyn Executor,
    target: Target,
    whole: ScanFixture,
    piece: usize,
    steps: usize,
    label: &str,
    compare: Compare,
) -> Vec<Vec<f32>> {
    let whole = ScanFixture {
        len: piece * steps,
        ..whole
    };
    let step = ScanFixture {
        len: piece,
        ..whole
    };
    let mut inputs = whole.inputs(31);
    let state = inputs.operands.last_mut().unwrap();
    state.iter_mut().for_each(|x| *x = 0.0);

    let scan = step.packed_slot_graph();
    let oracle = step.packed_graph();
    let (exe, entry, class) = load_graph_entry(exec, target, &scan.graph, label);

    let layout_rows = step.len + step.state_rows_of();
    let mut oracle_state = inputs.operands.last().unwrap().clone();
    let mut results = Vec::new();
    for index in 0..steps {
        let mut window = whole.window(&inputs, index * piece, piece);
        *window.operands.last_mut().unwrap() = oracle_state.clone();
        let got = step_once(exec, exe, entry, &step, &scan, &window)
            .unwrap_or_else(|e| panic!("{label}: step {index}: {e}"));
        if let Compare::Oracle = compare {
            let want = eval_oracle(&oracle.graph, &step.bind(&oracle, &window));
            assert_eq!(got.shape(), want.shape(), "{label}: step {index} shape");
            assert_close_scaled(
                got.as_f32().unwrap(),
                want.as_f32().unwrap(),
                class.tolerance(),
                &format!("{label}: step {index} packed result (y rows then s_out rows)"),
            );
            // The oracle's next carried state is the state rows of its own packed result.
            let want = want.as_f32().unwrap();
            let width = step.width;
            oracle_state = (0..step.heads)
                .flat_map(|h| {
                    let base = (h * layout_rows + step.len) * width;
                    want[base..base + step.state_rows_of() * width].to_vec()
                })
                .collect();
        }
        results.push(got.as_f32().unwrap().to_vec());
    }
    exec.unload(exe).unwrap();
    results
}

/// Load an executable with no weights and one entry for `graph` compiled for `target`, and the numerics
/// class that entry's program publishes: the class a result of it is compared within. A fixture graph
/// built here binds no weights: its operands are activation slots and carried state.
pub(crate) fn load_graph_entry(
    exec: &mut dyn Executor,
    target: Target,
    graph: &Graph,
    label: &str,
) -> (
    poot_executor::ExecutableId,
    poot_executor::EntryId,
    Tier2Class,
) {
    let store = WeightStore::builder().build();
    let map = WeightMap::builder(&store).build();
    let exe = exec
        .load_weights(Arc::new(store), Arc::new(map), None)
        .unwrap();
    let staged = poot_graph_plan::test_support::compile_single(graph, target, &OPTIONS)
        .unwrap_or_else(|e| panic!("{label}: the graph compiles: {e}"));
    let entry = exec.add_entry(exe, &staged).unwrap();
    (exe, entry, staged.numerics_class())
}

/// The numerics class the program of the scan `fixture` publishes on `target`: the class two device results of
/// that scan (a single launch and its stepped pieces) are compared within. Pieces and the whole differ in length
/// only, which the class does not read, so any length of one family and shape gives the one answer.
pub fn numerics_class(target: Target, fixture: &ScanFixture) -> Tier2Class {
    let scan = fixture.packed_slot_graph();
    poot_graph_plan::test_support::compile_single(&scan.graph, target, &OPTIONS)
        .unwrap_or_else(|e| panic!("the scan graph compiles: {e}"))
        .numerics_class()
}

/// One step of `entry` over `window`'s sequence operands; the packed result.
fn step_once(
    exec: &mut dyn Executor,
    exe: poot_executor::ExecutableId,
    entry: poot_executor::EntryId,
    step: &ScanFixture,
    scan: &ScanGraph,
    window: &poot_graph_ir::test_support::scan::ScanInputs,
) -> Result<HostTensor, poot_executor::ExecError> {
    let bound = step.bind(scan, window);
    let mut step_inputs = StepInputs::new();
    let sequence = &scan.operands[..scan.operands.len() - 1];
    for &id in sequence {
        let key = scan.graph.meta(id).slot_key().unwrap().clone();
        step_inputs.push(key, bound[&id].shape(), bound[&id].view());
    }
    exec.step(exe, entry, &step_inputs, &mut NoSync)?.to_host()
}

/// The [`DeviceTime`] `exec` reports for one step of the scan `fixture` on `target`: the entry is
/// loaded, stepped once, and unloaded. The device's own answer, so a backend built without device
/// timing returns `Unknown` and one built with it returns `Measured`.
pub fn device_time_of_step(
    exec: &mut dyn Executor,
    target: Target,
    fixture: &ScanFixture,
) -> DeviceTime {
    timed_step(exec, target, fixture).0
}

/// One scan step's [`DeviceTime`] and its packed result, so a caller can compare a timed device's
/// result with an untimed one's (timing must not change results).
pub fn timed_step(
    exec: &mut dyn Executor,
    target: Target,
    fixture: &ScanFixture,
) -> (DeviceTime, Vec<f32>) {
    let scan = fixture.packed_slot_graph();
    let (exe, entry, _) = load_graph_entry(exec, target, &scan.graph, "device time");
    let bound = fixture.bind(&scan, &fixture.inputs(7));
    let mut step_inputs = StepInputs::new();
    for &id in &scan.operands[..scan.operands.len() - 1] {
        let key = scan.graph.meta(id).slot_key().unwrap().clone();
        step_inputs.push(key, bound[&id].shape(), bound[&id].view());
    }
    let mut out = exec
        .step(exe, entry, &step_inputs, &mut NoSync)
        .expect("the scan steps");
    let time = out.device_time();
    let packed = out.to_host().expect("the packed result reads back");
    drop(out);
    exec.unload(exe).unwrap();
    (time, packed.as_f32().unwrap().to_vec())
}
