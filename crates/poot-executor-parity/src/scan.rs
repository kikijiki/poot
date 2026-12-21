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
use poot_graph_ir::{Graph, MatmulPrecision, OpKind, ValueId};
use poot_graph_plan::{CompileLimits, CompileOptions, KernelChoice, Plan, Target};
use poot_kernelgen::{
    BodyUse, DELTA_CHUNK_SIZE, DeltaChunkStage, KernelRequest, ScanKernel, TriMask,
};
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

/// Token-by-token FP64 reference for a single GDN head (matches `poot_blocks::recurrence::delta_rule_step`).
fn delta_rule_step_head_ref(
    window: &poot_graph_ir::test_support::scan::ScanInputs,
    head: usize,
    s_in: &[f32],
    len: usize,
    dim: usize,
) -> (Vec<f32>, Vec<f32>) {
    let q = &window.operands[0][head * len * dim..(head + 1) * len * dim];
    let k = &window.operands[1][head * len * dim..(head + 1) * len * dim];
    let v = &window.operands[2][head * len * dim..(head + 1) * len * dim];
    let g = &window.operands[3][head * len..(head + 1) * len];
    let beta = &window.operands[4][head * len..(head + 1) * len];
    let scale = 1.0f64 / (dim as f64).sqrt();
    let mut s: Vec<f64> = s_in.iter().map(|&x| f64::from(x)).collect();
    let mut o = vec![0.0f32; len * dim];
    let mut kv = vec![0.0f64; dim];
    for t in 0..len {
        let dec = f64::from(g[t]).exp();
        for x in &mut s {
            *x *= dec;
        }
        let k_row = &k[t * dim..(t + 1) * dim];
        let v_row = &v[t * dim..(t + 1) * dim];
        let q_row = &q[t * dim..(t + 1) * dim];
        let bt = f64::from(beta[t]);
        for j in 0..dim {
            let mut dot = 0.0f64;
            for r in 0..dim {
                dot += f64::from(k_row[r]) * s[r * dim + j];
            }
            kv[j] = dot;
        }
        for j in 0..dim {
            let delta = bt * (f64::from(v_row[j]) - kv[j]);
            for r in 0..dim {
                s[r * dim + j] += f64::from(k_row[r]) * delta;
            }
        }
        for j in 0..dim {
            let mut dot = 0.0f64;
            for r in 0..dim {
                dot += f64::from(q_row[r]) * scale * s[r * dim + j];
            }
            o[t * dim + j] = dot as f32;
        }
    }
    let s_out: Vec<f32> = s.into_iter().map(|x| x as f32).collect();
    (o, s_out)
}

/// Build tiled GQA (`H_k -> H_v` via `hv % h_k`) L2-normed `DeltaRule` inputs with realistic
/// negative log-decays and `beta in (0, 1)`, zero initial state (matching fresh prefill).
fn delta_rule_gqa_inputs(
    h_k: usize,
    h_v: usize,
    len: usize,
    dim: usize,
    seed: u64,
) -> poot_graph_ir::test_support::scan::ScanInputs {
    use poot_test_util::fill;

    let unit_rows = |mut raw: Vec<f32>| {
        for row in raw.chunks_mut(dim) {
            let norm = row.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
            row.iter_mut().for_each(|x| *x /= norm);
        }
        raw
    };
    let tile_gqa = |src: &[f32]| -> Vec<f32> {
        let stride = len * dim;
        let mut out = vec![0.0f32; h_v * stride];
        for hv in 0..h_v {
            let hk = hv % h_k;
            out[hv * stride..(hv + 1) * stride]
                .copy_from_slice(&src[hk * stride..(hk + 1) * stride]);
        }
        out
    };
    let q_k = unit_rows(fill(h_k * len * dim, seed + 1));
    let k_k = unit_rows(fill(h_k * len * dim, seed + 2));
    let q = tile_gqa(&q_k);
    let k = tile_gqa(&k_k);
    let v = fill(h_v * len * dim, seed + 3);
    let g: Vec<f32> = (0..h_v * len)
        .map(|i| -0.05 - 0.03 * ((i * 5 + i / len) % 4) as f32)
        .collect();
    let beta: Vec<f32> = (0..h_v * len)
        .map(|i| 0.3 + 0.5 * (((i * 3 + i / len) % 4) as f32 / 4.0))
        .collect();
    let s_in = vec![0.0f32; h_v * dim * dim];
    poot_graph_ir::test_support::scan::ScanInputs {
        operands: vec![q, k, v, g, beta, s_in],
    }
}

/// Run one `OpKind::Scan(DeltaRule)` graph on `exec` under `options`, asserting either the
/// chunkwise `FragmentTiled` plan (`expect_chunked == true`) or streaming `ScanKernel::DeltaRule`,
/// and return the packed `[1, H, L + D, D]` result for each step.
fn run_delta_rule_entry(
    exec: &mut dyn Executor,
    target: Target,
    fixture: &ScanFixture,
    windows: &[poot_graph_ir::test_support::scan::ScanInputs],
    options: &CompileOptions,
    expect_chunked: bool,
    label: &str,
) -> Vec<Vec<f32>> {
    let scan = fixture.packed_slot_graph();
    let staged = poot_graph_plan::test_support::compile_single(&scan.graph, target, options)
        .unwrap_or_else(|e| panic!("{label}: compile failed: {e}"));
    let mut found_scan = false;
    for (_, _, stage) in staged.stages() {
        for (eqn, plan) in stage.planned() {
            if !matches!(eqn.op, OpKind::Scan(_)) {
                continue;
            }
            found_scan = true;
            if expect_chunked {
                assert!(
                    matches!(
                        stage.kernel_choice(eqn),
                        KernelChoice::Generated(KernelRequest::DeltaChunk(_))
                    ),
                    "{label}: expected DeltaChunk pipeline, got {:?}",
                    stage.kernel_choice(eqn)
                );
                let Plan::Dispatches(dispatches) = plan else {
                    panic!("{label}: expected dispatches");
                };
                assert_eq!(
                    dispatches.len(),
                    3,
                    "{label}: expected 3-dispatch fused DeltaChunk pipeline, got {}",
                    dispatches.len()
                );
                let mut has_strict = false;
                let mut has_carry = false;
                let mut has_incl = false;
                let mut fragment_flops: u128 = 0;
                for d in dispatches.iter() {
                    let KernelChoice::Generated(KernelRequest::DeltaChunk(spec)) = d.choice()
                    else {
                        panic!(
                            "{label}: expected DeltaChunk dispatch choice, got {:?}",
                            d.choice()
                        );
                    };
                    let used = BodyUse::measure(d.body())
                        .unwrap_or_else(|e| panic!("{label}: BodyUse::measure: {e}"));
                    assert!(
                        !used.fragments.is_empty(),
                        "{label}: DeltaChunk stage {:?} must execute matrix fragments",
                        spec.stage
                    );
                    assert_eq!(
                        used.lds_bytes,
                        spec.lds_bytes(),
                        "{label}: DeltaChunk stage {:?} LDS mismatch",
                        spec.stage
                    );
                    let b = (spec.heads as u128) * (spec.len.div_ceil(DELTA_CHUNK_SIZE) as u128);
                    let c = DELTA_CHUNK_SIZE as u128;
                    let d_u = spec.dim as u128;
                    fragment_flops += match spec.stage {
                        DeltaChunkStage::WyPrep { .. } => 3 * (2 * b * c * c * d_u),
                        DeltaChunkStage::StateCarry { .. } => 3 * (2 * b * c * d_u * d_u),
                        DeltaChunkStage::ChunkOut { .. } => 2 * (2 * b * c * c * d_u),
                    };
                    match spec.stage {
                        DeltaChunkStage::WyPrep {
                            mask: TriMask::Strict,
                            ..
                        } => has_strict = true,
                        DeltaChunkStage::StateCarry { .. } => has_carry = true,
                        DeltaChunkStage::ChunkOut {
                            mask: TriMask::Inclusive,
                            ..
                        } => has_incl = true,
                        other => panic!("{label}: unexpected DeltaChunkStage {other:?}"),
                    }
                }
                let nc = fixture.len.div_ceil(DELTA_CHUNK_SIZE) as u128;
                let c = DELTA_CHUNK_SIZE as u128;
                let h_u = fixture.heads as u128;
                let d_u = fixture.width as u128;
                let total_flops =
                    h_u * nc * (5 * 2 * c * c * d_u + 3 * 2 * c * d_u * d_u + c * c * c / 3);
                assert!(
                    has_strict
                        && has_carry
                        && has_incl
                        && (fragment_flops as f64) >= 0.75 * (total_flops as f64),
                    "{label}: incomplete chunked plan (strict={has_strict}, carry={has_carry}, incl={has_incl}, fragment_flops={fragment_flops}/{total_flops})"
                );
            } else {
                assert!(
                    matches!(
                        stage.kernel_choice(eqn),
                        KernelChoice::Generated(KernelRequest::Scan(spec))
                            if spec.kernel == ScanKernel::DeltaRule
                    ),
                    "{label}: expected streaming ScanKernel::DeltaRule, got {:?}",
                    stage.kernel_choice(eqn)
                );
            }
        }
    }
    assert!(found_scan, "{label}: program has no OpKind::Scan");

    let store = WeightStore::builder().build();
    let map = WeightMap::builder(&store).build();
    let exe = exec
        .load_weights(Arc::new(store), Arc::new(map), None)
        .unwrap();
    let entry = exec.add_entry(exe, &staged).unwrap();
    let mut results = Vec::with_capacity(windows.len());
    for (idx, window) in windows.iter().enumerate() {
        let got = step_once(exec, exe, entry, fixture, &scan, window)
            .unwrap_or_else(|e| panic!("{label}: step {idx}: {e}"));
        results.push(got.as_f32().unwrap().to_vec());
    }
    exec.unload(exe).unwrap();
    results
}

/// POOT-1761 SC-001: chunk-batched `FragmentTiled` GPU `DeltaRule` prefill at
/// `L in {64, 100, 512, 1024, 2048}` (`D = 128, H_k = 16, H_v = 48` and small dims, including
/// padded tails `L % 64 != 0` and 2-step nonzero carried state) matches both token-by-token
/// `delta_rule_step` and streaming `ScanKernel::DeltaRule` for outputs and `s_out` within `1e-4`
/// abs/rel tolerance.
pub fn check_delta_rule_chunked_sc001(exec: &mut dyn Executor, target: Target) {
    const TOL: f32 = 1e-4;
    let narrow_opts = CompileOptions::new(CompileLimits::STANDARD);
    let exact_opts =
        CompileOptions::new(CompileLimits::STANDARD).with_matmul_precision(MatmulPrecision::Exact);

    // 1. Small dims (D=32, D=36 non-multiple-of-16, padded tail L=100, plus 2-step carried state).
    for (h_k, h_v, len, dim, steps) in [
        (2usize, 4usize, 64usize, 32usize, 2usize),
        (2, 4, 100, 32, 2),
        (2, 4, 100, 36, 1),
    ] {
        let label = format!("small H_k={h_k} H_v={h_v} L={len} D={dim} steps={steps}");
        let fixture = ScanFixture::delta_rule(h_v, len, dim, DELTA_CHUNK_SIZE);
        let windows: Vec<_> = (0..steps)
            .map(|s| delta_rule_gqa_inputs(h_k, h_v, len, dim, 100 + s as u64 * 17))
            .collect();
        let got_chunked =
            run_delta_rule_entry(exec, target, &fixture, &windows, &narrow_opts, true, &label);
        let got_serial =
            run_delta_rule_entry(exec, target, &fixture, &windows, &exact_opts, false, &label);

        let mut ref_states: Vec<Vec<f32>> = vec![vec![0.0f32; dim * dim]; h_v];
        for (step_idx, window) in windows.iter().enumerate() {
            assert_close_scaled(
                &got_chunked[step_idx],
                &got_serial[step_idx],
                TOL,
                &format!("{label} step {step_idx}: chunked vs ScanKernel::DeltaRule"),
            );
            let head_stride = (len + dim) * dim;
            for (h, state) in ref_states.iter_mut().enumerate() {
                let (want_y, want_s) = delta_rule_step_head_ref(window, h, state, len, dim);
                let base = h * head_stride;
                assert_close_scaled(
                    &got_chunked[step_idx][base..base + len * dim],
                    &want_y,
                    TOL,
                    &format!("{label} step {step_idx} head {h}: output vs delta_rule_step"),
                );
                assert_close_scaled(
                    &got_chunked[step_idx][base + len * dim..base + head_stride],
                    &want_s,
                    TOL,
                    &format!("{label} step {step_idx} head {h}: s_out vs delta_rule_step"),
                );
                *state = want_s;
            }
        }
    }

    // 2. Real GDN dims: D = 128, H_k = 16, H_v = 48 across L in {64, 100, 512, 1024, 2048}.
    let (h_k, h_v, dim) = (16usize, 48usize, 128usize);
    for len in [64usize, 100, 512, 1024, 2048] {
        let label = format!("real_dims H_k={h_k} H_v={h_v} L={len} D={dim}");
        let fixture = ScanFixture::delta_rule(h_v, len, dim, DELTA_CHUNK_SIZE);
        let window = delta_rule_gqa_inputs(h_k, h_v, len, dim, 500 + len as u64);
        let got_chunked = run_delta_rule_entry(
            exec,
            target,
            &fixture,
            std::slice::from_ref(&window),
            &narrow_opts,
            true,
            &label,
        );
        let got_serial = run_delta_rule_entry(
            exec,
            target,
            &fixture,
            std::slice::from_ref(&window),
            &exact_opts,
            false,
            &label,
        );
        // Every output and carried-state element across all 48 heads matches ScanKernel::DeltaRule.
        assert_close_scaled(
            &got_chunked[0],
            &got_serial[0],
            TOL,
            &format!("{label}: chunked vs ScanKernel::DeltaRule"),
        );
        // Spot-check representative heads across all GQA groups against token-by-token delta_rule_step.
        let head_stride = (len + dim) * dim;
        let zero_s = vec![0.0f32; dim * dim];
        for h in [0usize, 15, 31, 47] {
            let (want_y, want_s) = delta_rule_step_head_ref(&window, h, &zero_s, len, dim);
            let base = h * head_stride;
            assert_close_scaled(
                &got_chunked[0][base..base + len * dim],
                &want_y,
                TOL,
                &format!("{label} head {h}: output vs delta_rule_step"),
            );
            assert_close_scaled(
                &got_chunked[0][base + len * dim..base + head_stride],
                &want_s,
                TOL,
                &format!("{label} head {h}: s_out vs delta_rule_step"),
            );
        }
    }
}
