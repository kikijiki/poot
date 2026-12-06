//! The production engine loop on its own thread over the fixture device: the production engine plan,
//! startup metrics, driver engine and loop (POOT-1259). Only the device is faked, and a row can hold it
//! where it adds an entry or runs a step.

use std::time::Instant;

use poot_llm::driver::AdapterRef;
use poot_llm::encoders::Pooling;
use poot_llm::{GenerationControl, Sampler};

use super::*;
use crate::batch::engine::{DriverEngine, run_engine_thread};
use crate::config::TelemetryConfig;
use crate::lifecycle::{GenerationRequest, submit_admin};
use crate::metrics::Metrics;
use crate::startup::new_metrics;
use crate::tests::exposition::series;
use crate::tests::qwen2_fixture::{qwen2, write_adapter};
use crate::tests::submit_one;
use crate::types::{AdminRequest, EngineMsg, EngineView, PromptInput, Served};

/// A running engine and what the connection threads hold of it.
pub(super) struct Running {
    pub(super) served: Served,
    pub(super) metrics: Arc<Metrics>,
    /// The health the loop writes.
    pub(super) health: EngineHealth,
    thread: std::thread::JoinHandle<()>,
}

impl Running {
    /// Serve `model` over a fixture device that answers every pick, holding it at `add_gate` and
    /// `step_gate`.
    pub(super) fn start(
        model: Arc<ModelHandle>,
        add_gate: Option<Gate>,
        step_gate: Option<Gate>,
    ) -> Self {
        let (engine, queue) = mpsc::channel::<EngineMsg>();
        let (started_tx, started_rx) = mpsc::channel();
        let health = EngineHealth::starting();
        // The driver is built on the engine thread, as the server does: an executor is not `Send`.
        let thread = {
            let (model, health) = (Arc::clone(&model), health.clone());
            std::thread::spawn(move || {
                let executor = Probe {
                    inner: Engine::new(FixtureDevice {
                        target: spirv_target(),
                        memory: MemoryCounters::new(),
                        inflate_state: 0,
                        loaded_kernels: None,
                        free_bytes: Some(u64::MAX / 2),
                        capacity_bytes: None,
                        host_free: None,
                        unified_host_floor: false,
                        answers_picks: model.schema().step().is_some(),
                    }),
                    add_entries: Arc::default(),
                    add_gate,
                    step_gate,
                };
                let (started, _) =
                    build_with(&args(BackendChoice::Wgpu), &model, executor, roomy, &health);
                let Started { plan, driver } = started.expect("the plan builds");
                let mut metrics = new_metrics(
                    "fixture".to_string(),
                    &plan,
                    &driver.live_role_bytes(),
                    TelemetryConfig::CountersOnly,
                );
                // The server has been up for two seconds, so a row need not wait for the whole seconds
                // of uptime to leave zero.
                metrics.started -= Duration::from_secs(2);
                let metrics = Arc::new(metrics);
                let view = EngineView::new(plan.caps.clone());
                started_tx
                    .send((Arc::clone(&metrics), view.clone()))
                    .expect("the row waits");
                run_engine_thread(
                    DriverEngine::new(driver, model, view, &health),
                    queue,
                    &metrics,
                    &health,
                );
            })
        };
        let (metrics, view) = started_rx
            .recv_timeout(Duration::from_secs(120))
            .expect("the engine started");
        Self {
            served: Served {
                identity: None,
                pooling: Pooling::Mean,
                model,
                engine,
                view,
                images: None,
                max_queue_wait: Duration::from_secs(60),
            },
            metrics,
            health,
            thread,
        }
    }

    /// Close the queue and wait for the loop to end, so everything it publishes is published.
    pub(super) fn stop(self) -> Arc<Metrics> {
        drop(self.served);
        self.thread.join().expect("the engine thread ends");
        self.metrics
    }
}

/// Run `request` on `engine` while `adds` holds each entry it adds, and return how many it added.
/// `held` runs with each of them held. At every entry after the first, the stall wait that runs began
/// after the row released the entry before it: completing that entry restarted it.
fn through_each_entry(
    engine: &Running,
    adds: &GateKeeper,
    request: AdminRequest,
    mut held: impl FnMut(usize),
) -> usize {
    let queue = engine.served.engine.clone();
    // Not a scoped thread: a failed assertion must unwind past the keeper, which releases the engine,
    // without first waiting for this reply.
    let admin = std::thread::spawn(move || submit_admin(&queue, request));
    let deadline = Instant::now() + Duration::from_secs(120);
    let mut released: Option<Instant> = None;
    let mut entries = 0;
    loop {
        match adds.entered.recv_timeout(Duration::from_millis(10)) {
            Ok(()) => {
                entries += 1;
                let since = engine
                    .health
                    .waiting_since_for_test()
                    .expect("an administration job is work");
                let compiled = adds
                    .last_compile
                    .lock()
                    .expect("compile stamp")
                    .expect("each new adapter entry compiles before add_entry");
                assert!(
                    since < compiled,
                    "entry {entries} restarted the stall wait before executor.add_entry finished"
                );
                if let Some(released) = released {
                    assert!(
                        since >= released,
                        "completing entry {} did not restart the stall wait: the wait had run since \
                         {:?} before the row released it",
                        entries - 1,
                        released.duration_since(since)
                    );
                }
                held(entries);
                released = Some(Instant::now());
                adds.release.send(()).expect("the entry waits");
            }
            Err(_) if admin.is_finished() => break,
            Err(_) => assert!(Instant::now() < deadline, "the administration never ended"),
        }
    }
    admin
        .join()
        .expect("the administration thread")
        .expect("the administration succeeds");
    entries
}

/// `(poot_kv_cache_blocks_used, poot_kv_cache_usage_ratio)` as the exposition reads now.
fn kv_series(metrics: &Metrics) -> (f64, f64) {
    let series = series(&metrics.prometheus());
    (
        series["poot_kv_cache_blocks_used"],
        series["poot_kv_cache_usage_ratio"],
    )
}

/// POOT-1259: the KV pool's use as the production driver engine reports it. A sequence holds blocks from
/// the step after it opens until it is released: with its second step held, the loop has published
/// blocks in use and a non-zero usage ratio, and once the request is done both read 0.
///
/// Mutation: make `DriverEngine::kv_blocks` report every block free; the open sequence reads 0.
#[test]
fn an_open_sequence_shows_in_the_kv_gauges_until_it_is_released() {
    let (step_gate, steps) = gate(false);
    let engine = Running::start(fixture_model(), None, Some(step_gate));
    assert_eq!(kv_series(&engine.metrics), (0.0, 0.0), "an empty pool");
    steps.armed.store(true, Ordering::SeqCst);
    let request = {
        let (queue, metrics) = (engine.served.engine.clone(), Arc::clone(&engine.metrics));
        let request = GenerationRequest {
            prompt: PromptInput::text(vec![1, 2]),
            max_new: 4,
            sampler: Sampler::greedy(),
            stop: Vec::new(),
            ignore_eos: false,
            stream: false,
            lora_adapter: AdapterRef::Base,
        };
        std::thread::spawn(move || {
            submit_one(&queue, &metrics, request, &|| false, |_, _| {
                GenerationControl::Continue(())
            })
            .map(|completion| completion.tokens.len())
        })
    };
    let held = || {
        steps
            .entered
            .recv_timeout(Duration::from_secs(60))
            .expect("the engine reaches a step");
    };
    held();
    steps.release.send(()).expect("the step waits");
    // The second step is held, so what the first one published stands.
    held();
    let (used, ratio) = kv_series(&engine.metrics);
    assert!(
        used > 0.0 && ratio > 0.0,
        "an open sequence holds blocks: {used} used, ratio {ratio}"
    );
    steps.armed.store(false, Ordering::SeqCst);
    steps.release.send(()).expect("the step waits");
    let tokens = request
        .join()
        .expect("the request thread")
        .expect("the request is served");
    assert_eq!(tokens, 4);
    // The release is published before the client hears.
    assert_eq!(kv_series(&engine.metrics), (0.0, 0.0), "released");
    engine.stop();
}

/// POOT-1259: a LoRA load, and an unload that leaves an adapter loaded, compile many entries inside one
/// administration call. Each entry the driver prepares restarts the stall wait, so the stall timeout
/// bounds one compile and not the whole call, however long the call runs; an entry that does not
/// complete still turns `/health` `stalled`.
///
/// Mutation: install no entry observer in `DriverEngine::new`; at the second entry of the first load the
/// wait still runs from before the first.
#[test]
fn each_prepared_entry_of_a_lora_load_or_unload_restarts_the_stall_wait() {
    let (model, fixture) = qwen2();
    let (first, second) = (
        write_adapter(&fixture, 11, 4.0),
        write_adapter(&fixture, 77, 6.0),
    );
    let (add_gate, adds) = gate(false);
    let engine = Running::start(Arc::clone(&model), Some(add_gate), None);
    adds.armed.store(true, Ordering::SeqCst);
    let load = |name: &str, dir: &std::path::Path| AdminRequest::Load {
        name: name.to_string(),
        path: dir.to_string_lossy().into_owned(),
    };

    for (name, dir) in [("first", &first), ("second", &second)] {
        let entries = through_each_entry(&engine, &adds, load(name, dir), |_| {});
        assert!(entries > 1, "loading {name} prepares several entries");
    }
    // The unload leaves `second` loaded, so it prepares a new generation. Its second entry stays held
    // until `/health` says so.
    let unload = AdminRequest::Unload {
        name: "first".to_string(),
    };
    let entries = through_each_entry(&engine, &adds, unload, |entry| {
        if entry != 2 {
            return;
        }
        let bounded = engine
            .health
            .clone()
            .with_stall_timeout(Duration::from_millis(200));
        let deadline = Instant::now() + Duration::from_secs(60);
        loop {
            let (status, body) = get_health(&bounded, &model);
            if body["status"] == "stalled" {
                assert_eq!(status, "HTTP/1.1 503 Service Unavailable", "{body}");
                break;
            }
            assert!(
                Instant::now() < deadline,
                "a held entry never read stalled: {body}"
            );
            std::thread::sleep(Duration::from_millis(20));
        }
        // The same wait is within the server's own bound.
        let (status, body) = get_health(&engine.health, &model);
        assert_eq!(status, "HTTP/1.1 200 OK", "{body}");
    });
    assert!(entries > 1, "the unload prepares a new generation");

    adds.armed.store(false, Ordering::SeqCst);
    engine.stop();
    for dir in [first, second] {
        let _ = std::fs::remove_dir_all(dir);
    }
}

/// A request refused with `NoRoom` after `Driver::open` evicted unreferenced cached prefixes still
/// publishes the freed KV blocks when no sequence is open, so `poot_kv_cache_blocks_used` and
/// `poot_kv_cache_usage_ratio` drop back to 0 instead of keeping the evicted prefix's blocks.
///
/// Mutation: omit `self.refresh_gauges()` before `reject_job` on `Opening::NoRoom` in `Scheduler::admit`;
/// the idle pool keeps reporting 1 used block (`0.5` ratio) after the prefix was evicted.
#[test]
fn a_request_refused_for_lack_of_kv_room_publishes_the_prefix_blocks_it_evicted() {
    let model = fixture_model();
    let (engine_tx, queue) = mpsc::channel::<EngineMsg>();
    let (started_tx, started_rx) = mpsc::channel();
    let health = EngineHealth::starting();
    let thread = {
        let (model, health) = (Arc::clone(&model), health.clone());
        std::thread::spawn(move || {
            let executor = Probe {
                inner: Engine::new(FixtureDevice {
                    target: spirv_target(),
                    memory: MemoryCounters::new(),
                    inflate_state: 0,
                    loaded_kernels: None,
                    free_bytes: Some(u64::MAX / 2),
                    capacity_bytes: None,
                    host_free: None,
                    unified_host_floor: false,
                    answers_picks: true,
                }),
                add_entries: Arc::default(),
                add_gate: None,
                step_gate: None,
            };
            let rows = [NonZeroUsize::MIN];
            let max_seq = NonZeroUsize::new(64).expect("nonzero");
            let options = driver_options(
                &model,
                Workload::Generate {
                    rows: rows[0],
                    max_seq,
                },
                DraftPolicy::Off,
                None,
                None,
            );
            let pool = PoolShape {
                blocks: NonZeroUsize::new(2).expect("nonzero"),
                max_seqs: rows[0],
            };
            let driver = Driver::new(Arc::clone(&model), Box::new(executor), options)
                .expect("driver opens")
                .prepare(&ServingShapes {
                    layout: AdmittedKvLayout::Paged(pool),
                    rows: &rows,
                    heads: &[EntrySuffix::GREEDY],
                    warm: Warm::Admitted,
                    windows: &[],
                    adapters: &[],
                    chain: None,
                })
                .expect("shapes prepare");
            let caps = driver.caps().expect("prepared").clone();
            let metrics = Arc::new(test_metrics("evicted-prefix-no-room"));
            metrics.cache.kv_total_blocks.store(2, Ordering::Relaxed);
            let view = EngineView::new(caps);
            started_tx
                .send(Arc::clone(&metrics))
                .expect("the row waits");
            run_engine_thread(
                DriverEngine::new(driver, model, view, &health),
                queue,
                &metrics,
                &health,
            );
        })
    };
    let metrics = started_rx
        .recv_timeout(Duration::from_secs(120))
        .expect("the engine started");

    // 17 prompt tokens + 4 generated = 21 positions (2 blocks): finishes and caches 1 full 16-token block.
    let first = submit_one(
        &engine_tx,
        &metrics,
        GenerationRequest {
            prompt: PromptInput::text(vec![1; 17]),
            max_new: 4,
            sampler: Sampler::greedy(),
            stop: Vec::new(),
            ignore_eos: true,
            stream: false,
            lora_adapter: AdapterRef::Base,
        },
        &|| false,
        |_, _| GenerationControl::Continue(()),
    )
    .expect("two blocks fit the pool");
    assert_eq!(first.tokens.len(), 4);
    assert_eq!(
        metrics
            .cache
            .prefix_registered_tokens
            .load(Ordering::Relaxed),
        16
    );
    assert_eq!(
        kv_series(&metrics),
        (1.0, 0.5),
        "the cached prefix holds 1 of 2 blocks"
    );

    // 20 prompt tokens + 20 generated = 40 positions (3 blocks, within max_seq = 64): `Driver::open`
    // evicts the cached prefix block and still answers `NoRoom` on the 2-block pool.
    let err = submit_one(
        &engine_tx,
        &metrics,
        GenerationRequest {
            prompt: PromptInput::text(vec![2; 20]),
            max_new: 20,
            sampler: Sampler::greedy(),
            stop: Vec::new(),
            ignore_eos: true,
            stream: false,
            lora_adapter: AdapterRef::Base,
        },
        &|| false,
        |_, _| GenerationControl::Continue(()),
    )
    .expect_err("three blocks exceed the two-block pool");
    assert!(
        err.to_string()
            .contains("the KV pool cannot hold the request: 1 more blocks needed"),
        "{err}"
    );
    assert_eq!(
        kv_series(&metrics),
        (0.0, 0.0),
        "the evicted prefix block is no longer reported as in use"
    );

    drop(engine_tx);
    thread.join().expect("the engine thread ends");
    assert_eq!(kv_series(&metrics), (0.0, 0.0));
}
