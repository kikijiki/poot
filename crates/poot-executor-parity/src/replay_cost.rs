//! POOT-1254: the host cost per replay the engine publishes for a real device. The engine measures every
//! `Device::replay` call and takes out what the device says it blocked in (`Device::blocked_time`), so a lane
//! states the host microseconds a replay of its backend costs. The row is the same on every backend; each
//! device lane runs it on its own device.

use std::sync::Arc;

use poot_eval::test_support::StepFixture;
use poot_executor::{Executor, NoSync};
use poot_graph_ir::{Builder, Slot, TensorType};
use poot_graph_plan::Target;
use poot_profile::ReplayTiming;
use poot_tensor::HostTensor;

use crate::error::CallContext;
use crate::{BoundStep, Fixture, ParityError, RowCheck, fixture_weights, staged_on, store_for};

/// How many times the row steps the fixture: the first step records, and every step replays.
const STEPS: usize = 4;

/// A GPU fixture of two dispatches: two matrix products over an activation slot, which are two launches (one
/// contraction does not absorb another).
pub fn two_dispatches() -> Result<Fixture, ParityError> {
    let build = || "replay cost: build the fixture".to_string();
    let b = Builder::for_tests();
    let x = b
        .slot_named(Slot::Activation, "x", TensorType::f32(vec![8, 16]))
        .at(build)?;
    let first = b
        .constant("first", TensorType::f32(vec![16, 16]))
        .at(build)?;
    let second = b
        .constant("second", TensorType::f32(vec![16, 16]))
        .at(build)?;
    let hidden = b.matmul(x, first).at(build)?;
    let out = b.matmul(hidden, second).at(build)?;
    let graph = b.finish(out).at(build)?;
    let store = store_for(&graph);
    let key = graph
        .meta(x.id())
        .slot_key()
        .expect("a slot has a key")
        .clone();
    Ok(Fixture {
        name: "two_dispatches",
        graph,
        store,
        steps: vec![vec![StepFixture {
            key,
            tensor: HostTensor::f32(vec![8, 16], vec![0.5; 128]),
        }]],
    })
}

/// A fixture the size of a real decode step: `layers` layers of `per_layer` matrix products each, every product with a
/// weight of its own, so the recording holds `layers * per_layer` launches and the load writes as many weights. A dense
/// model's decode step is 28 to 36 layers of about 18 launches. One contraction does not absorb another, so each
/// product is one launch.
pub fn decode_sized(layers: usize, per_layer: usize) -> Result<Fixture, ParityError> {
    let build = || format!("replay cost: build the {layers}-layer fixture");
    let b = Builder::new(poot_graph_ir::TraceLimits::for_tests());
    let x = b
        .slot_named(Slot::Activation, "x", TensorType::f32(vec![8, 16]))
        .at(build)?;
    let mut hidden = x;
    for layer in 0..layers {
        for product in 0..per_layer {
            let weight = b
                .constant(
                    &format!("layer{layer}_product{product}"),
                    TensorType::f32(vec![16, 16]),
                )
                .at(build)?;
            hidden = b.matmul(hidden, weight).at(build)?;
        }
    }
    let graph = b.finish(hidden).at(build)?;
    let store = store_for(&graph);
    let key = graph
        .meta(x.id())
        .slot_key()
        .expect("a slot has a key")
        .clone();
    Ok(Fixture {
        name: "decode_sized",
        graph,
        store,
        steps: vec![vec![StepFixture {
            key,
            tensor: HostTensor::f32(vec![8, 16], vec![0.5; 128]),
        }]],
    })
}

/// Step `fixture`'s first step [`STEPS`] times on `exec` and return what the engine's profile says the replay
/// calls cost. The row holds when every replay call of those steps is counted, the device separated its
/// waits on each, and the host cost per replay is a nonzero figure.
pub fn run_replay_host_cost_is_reported(
    exec: &mut dyn Executor,
    target: Target,
    fixture: &Fixture,
) -> Result<ReplayTiming, ParityError> {
    let call = |what: &'static str| move || format!("replay cost of {}: {what}", fixture.name);
    let exe = exec
        .load_weights(
            Arc::new(fixture.store.clone()),
            fixture_weights(fixture),
            None,
        )
        .at(call("load_weights"))?;
    let program = staged_on(exec, fixture, target);
    let entry = exec.add_entry(exe, &program).at(call("add_entry"))?;
    let step = fixture
        .steps
        .first()
        .ok_or_else(|| RowCheck::NoStep.at("replay cost"))?;
    let mark = exec.stats().timing.mark();
    for _ in 0..STEPS {
        exec.step(
            exe,
            entry,
            &BoundStep::new(&fixture.graph, step)?.inputs(),
            &mut NoSync,
        )
        .at(call("step"))?;
    }
    let stats = exec.stats();
    let report = poot_profile::Report::window(&stats.timing, &mark, &[entry.raw()]);
    exec.unload(exe).at(call("unload"))?;

    let replay = report.host.replay;
    let counted = replay.replays == (STEPS * program.stages().count()) as u64;
    let reported = replay.host_us_per_replay().is_some_and(|us| us > 0.0);
    if !counted || !reported {
        return Err(RowCheck::NoReplayHostCost { replay }.at(fixture.name));
    }
    Ok(replay)
}
