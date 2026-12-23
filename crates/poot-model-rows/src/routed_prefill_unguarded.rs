//! Backend-parameterized POOT-1038 acceptance row: the registered Qwen4Exp routed-expert prefill
//! compiles through the full pipeline (`fuse` runs, its attention is the block-selected kernel, the
//! router contraction plans a generated tiled schedule) and completes on a live device within
//! [`DEADLINE`], matching the CPU oracle's logits.
//!
//! Callers supply the opened [`Executor`], its [`Target`], a short backend label for diagnostics, and
//! the CPU oracle evaluator (`poot_eval::test_support::weight_map_oracle::eval_mapped`), keeping
//! `poot-model-rows` free of `poot-eval`.

use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

use poot_executor::{Executor, NoSync};
use poot_executor_parity::token_step::TokenStep;
use poot_graph_ir::{Graph, SlotKey};
use poot_graph_plan::{KernelChoice, Target};
use poot_kernelgen::{ContractionSpec, KernelRequest};
use poot_models::model::Model;
use poot_models::registry::Registry;
use poot_models::test_support::weight_map;
use poot_quant::weights::WeightStore;
use poot_tensor::HostTensor;
use poot_weights::WeightMap;

use crate::exact_options;

/// A hang past this aborts the process: the row is red, never a skip.
const DEADLINE: Duration = Duration::from_secs(120);
/// The prompt is a whole number of the fixture's blocks of two, and fills its cache.
const PROMPT: usize = weight_map::CAPACITY;

/// Evaluator matching `poot_eval::test_support::weight_map_oracle::eval_mapped`.
pub type EvalMapped = dyn Fn(
    &Graph,
    &WeightStore,
    &WeightMap,
    &[(SlotKey, HostTensor)],
    &[HostTensor],
) -> (HostTensor, Vec<HostTensor>);

/// The registered Qwen4Exp fixture: its model, its store and its weight map.
struct Fixture {
    model: Box<dyn Model>,
    store: Arc<WeightStore>,
    map: Arc<WeightMap>,
}

fn fixture() -> Fixture {
    let registry = Registry::builtin().expect("the builtin registry");
    let entry = registry
        .entries()
        .iter()
        .find(|entry| entry.family.as_str() == "qwen4exp")
        .expect("qwen4exp is registered");
    let fixture = poot_models::test_support::family_fixtures::base(entry.family);
    let model = (entry.build)(&fixture.raw(), &fixture.store).expect("the fixture builds");
    let map = Arc::new(model.model.weights().clone());
    Fixture {
        model: model.model,
        store: Arc::new(fixture.store),
        map,
    }
}

/// The prefill of the whole prompt: tokens inside the vocabulary and away from its end-of-sequence id.
fn prompt() -> TokenStep {
    let ids: Vec<i32> = (0..PROMPT as i32).map(|t| (3 * t + 1) % 40).collect();
    TokenStep::new(&ids, 0)
}

fn is_tiled(choice: &KernelChoice) -> bool {
    matches!(
        choice,
        KernelChoice::Generated(KernelRequest::Contraction(
            ContractionSpec::DenseTiled(_) | ContractionSpec::SiblingTiled(_)
        ))
    )
}

/// What `compile` planned for the prefill.
struct PlanFacts {
    passes: Vec<&'static str>,
    /// Contractions planned on a generated tiled schedule.
    tiled: usize,
    /// Router-logits contractions (`[PROMPT, experts]`) planned on a generated tiled schedule.
    tiled_routers: usize,
}

fn plan(graph: &Graph, target: &Target, experts: usize) -> PlanFacts {
    let program = poot_graph_plan::compile(
        graph,
        target,
        &poot_graph_plan::CompileOptions::new(poot_graph_plan::CompileLimits::STANDARD)
            .with_matmul_precision(poot_graph_ir::MatmulPrecision::Exact),
    )
    .expect("the prefill compiles");
    let router_shape = [PROMPT, experts];
    let (mut tiled, mut tiled_routers) = (0, 0);
    let g = program.graph();
    for eqn in g.eqns() {
        if is_tiled(program.kernel_choice(eqn)) {
            tiled += 1;
            if g.aval(eqn.out).shape == router_shape {
                tiled_routers += 1;
            }
        } else if matches!(eqn.op, poot_graph_ir::OpKind::SideOutput { .. })
            && g.aval(eqn.out).shape == router_shape
            && let [poot_graph_ir::Atom::Value(parent_val)] = eqn.inputs.as_slice()
            && let Some(parent_eqn) = g.eqns().iter().find(|e| e.out == *parent_val)
            && is_tiled(program.kernel_choice(parent_eqn))
        {
            tiled_routers += 1;
        }
    }
    PlanFacts {
        passes: program.passes().collect(),
        tiled,
        tiled_routers,
    }
}

/// The CPU oracle's logits for `graph`: the fixture's weights through its map, every slot its step
/// input, every state zero (at its own dtype).
fn oracle_logits(
    fixture: &Fixture,
    graph: &Graph,
    step: &TokenStep,
    eval_mapped: &EvalMapped,
) -> HostTensor {
    let zeros: Vec<HostTensor> = graph
        .state()
        .map(|(state, _)| {
            let aval = graph.aval(state);
            match aval.dtype {
                poot_tensor::DType::I32 => {
                    HostTensor::i32(aval.shape.clone(), vec![0; aval.numel()])
                }
                _ => HostTensor::zeros_of(aval.dtype, aval.shape.clone()),
            }
        })
        .collect();
    eval_mapped(graph, &fixture.store, &fixture.map, &step.slots(), &zeros).0
}

struct Run {
    logits: HostTensor,
    recording: Duration,
    replay: Duration,
    engine_wall: Duration,
}

/// Loads, records and replays the prefill compiled for `target` on `exec`.
fn run(
    exec: &mut dyn Executor,
    target: Target,
    fixture: &Fixture,
    graph: &Graph,
    step: &TokenStep,
) -> Run {
    let staged = poot_graph_plan::test_support::compile_single(graph, target, &exact_options())
        .expect("the prefill compiles");
    let exe = exec
        .load_weights(Arc::clone(&fixture.store), Arc::clone(&fixture.map), None)
        .expect("weights load");
    let entry = exec.add_entry(exe, &staged).expect("the entry loads");
    let mark = exec.stats().timing.mark();
    let started = Instant::now();
    let logits = exec
        .step(exe, entry, &step.inputs(), &mut NoSync)
        .expect("the recording step")
        .to_host()
        .expect("logits read back");
    let recording = started.elapsed();
    let started = Instant::now();
    let replayed = exec
        .step(exe, entry, &step.inputs(), &mut NoSync)
        .expect("the replay step")
        .to_host()
        .expect("replayed logits read back");
    let replay = started.elapsed();
    // The replay re-prefills over the state the recording left, so its logits differ; it must still be finite.
    assert!(
        replayed.as_f32().unwrap().iter().all(|v| v.is_finite()),
        "replayed logits {:?}",
        replayed.as_f32().unwrap()
    );
    let timing = exec.stats().timing;
    let engine_wall = timing
        .entries_with_activity_since(&mark)
        .into_iter()
        .map(|id| timing.cumulative(id).host.wall)
        .sum();
    exec.remove_entry(exe, entry).expect("the entry is removed");
    exec.unload(exe).expect("the executable unloads");
    Run {
        logits,
        recording,
        replay,
        engine_wall,
    }
}

/// Runs `work` with a watchdog: past [`DEADLINE`] the process aborts, so a hang is red. A panic in `work`
/// disarms the watchdog too (its message is the failure).
fn within_deadline<T>(what: &str, work: impl FnOnce() -> T) -> T {
    struct Disarm(mpsc::Sender<()>);
    impl Drop for Disarm {
        fn drop(&mut self) {
            let _ = self.0.send(());
        }
    }
    let (done, finished) = mpsc::channel::<()>();
    let what = what.to_string();
    let watchdog = std::thread::spawn(move || {
        if finished.recv_timeout(DEADLINE) == Err(mpsc::RecvTimeoutError::Timeout) {
            eprintln!("HANG: {what} did not complete within {DEADLINE:?}");
            std::process::abort();
        }
    });
    let disarm = Disarm(done);
    let out = work();
    drop(disarm);
    watchdog.join().unwrap();
    out
}

/// Run the POOT-1038 unguarded routed-expert prefill check on `exec` for `target`.
pub fn assert_routed_prefill_unguarded(
    exec: &mut dyn Executor,
    target: Target,
    backend_label: &str,
    eval_mapped: &EvalMapped,
) {
    let fixture = fixture();
    let step = prompt();
    let graph = weight_map::trace(&*fixture.model, &fixture.map, PROMPT, weight_map::CAPACITY);
    // The plan rows run before anything executes: a plan without the passes is a red row without a launch.
    let facts = plan(&graph, &target, 4);
    // The QSA layer's attention is the block-selected op, planned straight to its kernel: no dense attention
    // for `flash_attention` to fuse, which the dense families' rows still assert.
    assert!(facts.passes.contains(&"fuse"), "fuse: the program runs it");
    assert!(
        facts.tiled_routers > 0,
        "the router-logits contraction plans a generated tiled schedule"
    );

    let result = within_deadline("routed prefill", || {
        run(exec, target, &fixture, &graph, &step)
    });
    eprintln!(
        "POOT-1038 {backend_label}: tiled={} routers={} recording={:?} replay={:?} engine_wall={:?}",
        facts.tiled, facts.tiled_routers, result.recording, result.replay, result.engine_wall
    );
    let (got, want) = (
        result.logits.as_f32().unwrap(),
        oracle_logits(&fixture, &graph, &step, eval_mapped)
            .as_f32()
            .unwrap()
            .to_vec(),
    );
    assert!(got.iter().all(|v| v.is_finite()), "logits {got:?}");
    assert_eq!(got.len(), want.len(), "logits length");
    for (index, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!(
            (g - w).abs() <= 1e-3 * (1.0 + w.abs()),
            "logit {index}: device {g}, oracle {w}"
        );
    }
}
