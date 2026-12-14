//! The loop's release, failure and lifecycle rows over the recording fake: cancellation, the prefix a
//! release registers, the engine thread's death, and the faults a step can end in.

use std::net::IpAddr;
use std::num::NonZeroUsize;

use poot_llm::driver::{PrefixOutcome, Release};

use super::*;
use crate::engine_plan::{Death, EngineState};
use crate::lifecycle::JobGuard;
use crate::types::EncodeRow;

/// SC-005 (R477-011): a non-streaming request whose client disconnects is cancelled and its slot released
/// within one step. The request never ends on its own and streams nothing, so only the hang-up probe can
/// tell the engine; the `JobGuard` that drops as `submit` returns sets the job's cancel flag, and the
/// release follows the next step boundary. Mutation: ignore the hang-up for non-streaming requests (drop
/// the `client_gone` poll in `submit`); the request keeps running, `submit` never returns and the row goes
/// red on its deadline.
#[test]
fn a_non_streaming_request_whose_client_hangs_up_is_released_within_one_step() {
    let mut engine = RecordingEngine::new(1).picking(|_, _| {
        std::thread::sleep(Duration::from_millis(1));
        vec![7]
    });
    engine.max_seq = usize::MAX / 2;
    let log = Arc::clone(&engine.log);
    let (tx, rx) = mpsc::channel::<EngineMsg>();
    let metrics = Arc::new(test_metrics("submit-cancel"));
    let health = EngineHealth::serving_for_test("fake", 1, 64);
    let thread = {
        let (metrics, health) = (Arc::clone(&metrics), health.clone());
        std::thread::spawn(move || run_engine_thread(engine, rx, &metrics, &health))
    };
    let started = Instant::now();
    let (result_tx, result_rx) = mpsc::channel();
    let submit_tx = tx.clone();
    let submit_metrics = Arc::clone(&metrics);
    std::thread::spawn(move || {
        let outcome = submit_one(
            &submit_tx,
            &submit_metrics,
            generation_request("ab", 1_000_000, false),
            &|| started.elapsed() > Duration::from_millis(150),
            |_, _| GenerationControl::Continue(()),
        )
        .map(drop);
        let _ = result_tx.send(outcome);
    });
    let result = result_rx
        .recv_timeout(Duration::from_secs(60))
        .expect("submit never returned: the hang-up was ignored and the request kept running");
    let error = result.expect_err("a hung-up client cancels");
    assert!(
        matches!(error, GenerationError::ClientCancelled),
        "{error:?}"
    );
    let deadline = Instant::now() + Duration::from_secs(60);
    let release = loop {
        let events = log.lock().unwrap().clone();
        if let Some(index) = events
            .iter()
            .position(|event| matches!(event, Event::Release { .. }))
        {
            break (index, events);
        }
        assert!(
            Instant::now() < deadline,
            "the slot was never released after the client left"
        );
        std::thread::sleep(Duration::from_millis(2));
    };
    let (index, events) = release;
    assert!(
        matches!(
            events[index],
            Event::Release {
                mode: Release::Finished,
                ..
            }
        ),
        "{:?}",
        events[index]
    );
    drop(tx);
    thread.join().expect("the loop ends once the queue closes");
    let events = log.lock().unwrap().clone();
    let steps_after = events[index..]
        .iter()
        .filter(|event| matches!(event, Event::Step(_)))
        .count();
    assert_eq!(steps_after, 0, "no step runs after the release");
}

/// The cancel flag in isolation: set during step 3, the request is released before step 4, and nothing
/// runs for it after. Also the ordering rule for a cancel during a step: the release comes after that
/// step's commit, never in the middle of it, so the engine still owns what the step used.
#[test]
fn a_cancel_during_a_step_releases_after_that_step_commits_and_before_the_next() {
    let (job, submitted) = JobSpec::new("ab", 1000).build();
    let cancel = Arc::clone(&submitted.cancel);
    let mut engine = RecordingEngine::new(1)
        .picking(|_, _| vec![7])
        .on_step(move |step, _| {
            if step == 3 {
                cancel.store(true, Ordering::SeqCst);
            }
            Ok(())
        });
    let (tx, rx) = mpsc::channel();
    tx.send(EngineMsg::Generate(Box::new(job))).unwrap();
    drop(tx);
    let metrics = test_metrics("cancel-order");
    assert!(matches!(
        run_engine(&mut engine, &rx, &metrics, &EngineHealth::starting()),
        Exit::Shutdown
    ));
    let events = engine.events();
    let third_step = events
        .iter()
        .enumerate()
        .filter(|(_, event)| matches!(event, Event::Step(_)))
        .nth(2)
        .map(|(index, _)| index)
        .unwrap();
    assert!(
        matches!(events[third_step + 1], Event::Commit { .. }),
        "the cancelled step's picks are committed first: {events:?}"
    );
    assert!(
        matches!(events[third_step + 2], Event::Release { .. }),
        "then the sequence is released: {events:?}"
    );
    assert_eq!(
        events.len(),
        third_step + 3,
        "nothing runs after: {events:?}"
    );
    assert_eq!(metrics.requests_cancelled.load(Ordering::Relaxed), 1);
    drop(submitted);
}

/// A `JobGuard` sets the cancel flag however its owner stops waiting, and not before.
#[test]
fn a_job_guard_sets_the_cancel_flag_when_dropped() {
    let (guard, cancel) = JobGuard::new();
    assert!(!cancel.load(Ordering::SeqCst));
    drop(guard);
    assert!(cancel.load(Ordering::SeqCst));
}

fn two_requests_over_one_prompt(recurrent: bool) -> (RecordingEngine, Arc<Metrics>) {
    let mut engine = RecordingEngine::new(1);
    engine.recurrent = recurrent;
    let (_exit, metrics, submitted) = serve(
        &mut engine,
        vec![JobSpec::new("abcdefghi", 1), JobSpec::new("abcdefghi", 1)],
    );
    let tokens: Vec<Vec<u32>> = submitted
        .iter()
        .map(|request| match outcome(request).1 {
            GenEvent::Done(completion) => completion.into_completion().tokens,
            GenEvent::Failed(failure) => panic!("the request failed: {failure}"),
            GenEvent::Token(..) => unreachable!("outcome stops at the terminal"),
        })
        .collect();
    assert_eq!(
        tokens[0], tokens[1],
        "the second request returns the cold run's tokens"
    );
    (engine, metrics)
}

/// SC-007: the loop releases a finished sequence through the engine and routes the outcome. On a
/// recurrent-state fixture the release is `Skipped(RecurrentState)`, nothing registers, and the second
/// request over the same prompt opens with nothing reused and runs a full prefill; on a dense fixture the
/// release registers the prompt's whole blocks and the second request reuses them. Mutation: skip the
/// `ServeEngine::release` call on finish; the sequence stays open on a one-slot engine, the second
/// request finds no room, fails, and the row goes red. (The guard itself is `Driver::release`'s, proven
/// in `poot-llm`; this row is the loop calling it, so the hybrid evidence is fake-level: no served hybrid
/// fixture exists.)
#[test]
fn a_finished_request_is_released_and_a_recurrent_model_registers_no_prefix() {
    let (dense, metrics) = two_requests_over_one_prompt(false);
    let reused: Vec<usize> = dense
        .events()
        .iter()
        .filter_map(|event| match event {
            Event::Open { reused, .. } => Some(*reused),
            _ => None,
        })
        .collect();
    assert_eq!(
        reused,
        vec![0, 8],
        "the dense prefix is registered and reused"
    );
    assert_eq!(
        metrics
            .cache
            .prefix_registered_tokens
            .load(Ordering::Relaxed),
        16
    );
    assert_eq!(metrics.cache.prefix_hit_tokens.load(Ordering::Relaxed), 8);

    let (hybrid, metrics) = two_requests_over_one_prompt(true);
    let reused: Vec<usize> = hybrid
        .events()
        .iter()
        .filter_map(|event| match event {
            Event::Open { reused, .. } => Some(*reused),
            _ => None,
        })
        .collect();
    assert_eq!(reused, vec![0, 0], "a recurrent model reuses nothing");
    assert_eq!(
        metrics
            .cache
            .prefix_registered_tokens
            .load(Ordering::Relaxed),
        0
    );
    assert_eq!(
        metrics
            .cache
            .prefix_skipped_releases
            .load(Ordering::Relaxed),
        2
    );
}

/// A real `GET /health` through the production `handle`: status line and JSON body.
pub(super) fn health_over_http(health: &EngineHealth) -> (String, serde_json::Value) {
    let model_path = write_tiny_gguf();
    let model = load_handle(&model_path);
    let _ = std::fs::remove_file(&model_path);
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let mut client = TcpStream::connect(listener.local_addr().unwrap()).expect("connect");
    client
        .set_read_timeout(Some(Duration::from_secs(20)))
        .expect("bound the read");
    let (server, _) = listener.accept().expect("accept");
    client
        .write_all(b"GET /health HTTP/1.1\r\n\r\n")
        .expect("write request");
    let (served, _queue) = served_over(model, 1);
    let metrics = test_metrics("health");
    let policy = LoraAdminPolicy::from_configured_key(IpAddr::from([127, 0, 0, 1]), None)
        .expect("loopback policy");
    handle(
        server,
        Instant::now(),
        &served,
        health,
        &metrics,
        &test_limits(),
        &policy,
    )
    .expect("handled");
    let mut response = String::new();
    client.read_to_string(&mut response).expect("read response");
    let status = response.lines().next().unwrap_or_default().to_string();
    let body = response.split("\r\n\r\n").nth(1).unwrap_or_default();
    (status, serde_json::from_str(body).expect("json body"))
}

/// Wait until `health` leaves `Serving`, which the engine thread's last act does.
fn wait_for_death(health: &EngineHealth) -> EngineState {
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        let state = health.state();
        if !matches!(state, EngineState::Serving { .. }) || Instant::now() > deadline {
            return state;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// SC-009: the fake's `step` panics mid-request. The engine thread's guard publishes `Dead(Panicked)`
/// with the panic's message, so `/health` is 503 `dead` with that reason within one poll, and the
/// in-flight request gets a typed error (its reply channel closes) instead of hanging. Mutation: drop the
/// thread's drop guard (forget it); `/health` stays `serving` and the row goes red.
#[test]
fn a_panicking_step_makes_health_dead_with_the_reason_and_fails_the_request() {
    let engine = RecordingEngine::new(1).on_step(|step, _| {
        if step == 2 {
            panic!("fake step blew up");
        }
        Ok(())
    });
    let health = EngineHealth::serving_for_test("fake", 1, 64);
    let (tx, rx) = mpsc::channel::<EngineMsg>();
    let metrics = Arc::new(test_metrics("panic"));
    let thread = {
        let (metrics, health) = (Arc::clone(&metrics), health.clone());
        std::thread::spawn(move || run_engine_thread(engine, rx, &metrics, &health))
    };
    let error = submit_one(
        &tx,
        &metrics,
        generation_request("ab", 10, false),
        &|| false,
        |_, _| GenerationControl::Continue(()),
    )
    .expect_err("the request cannot finish");
    assert!(
        matches!(error, GenerationError::ReplyChannelClosed),
        "{error:?}"
    );
    let state = wait_for_death(&health);
    let EngineState::Dead(Death::Panicked(reason)) = &state else {
        panic!("the engine must be dead after a panic: {state:?}");
    };
    assert!(reason.contains("fake step blew up"), "{reason}");
    let (status, body) = health_over_http(&health);
    assert_eq!(status, "HTTP/1.1 503 Service Unavailable", "{body}");
    assert_eq!(body["status"], "dead", "{body}");
    assert_eq!(body["cause"], "panicked", "{body}");
    assert!(
        body["reason"]
            .as_str()
            .unwrap()
            .contains("fake step blew up"),
        "{body}"
    );
    assert_eq!(body["engine_loaded"], false, "{body}");
    drop(tx);
    thread.join().expect("the thread returns its engine");
}

/// A fault ends the loop and the engine is dead with the fault's reason; every request, active and
/// queued, gets the typed failure with that reason (a 500 the producer counted once).
#[test]
fn a_faulting_step_fails_every_request_and_marks_the_engine_dead_with_the_fault() {
    let engine = RecordingEngine::new(1).on_step(|step, _| {
        if step == 2 {
            return Err(faulted("device lost"));
        }
        Ok(())
    });
    let health = EngineHealth::serving_for_test("fake", 1, 64);
    let (tx, rx) = mpsc::channel::<EngineMsg>();
    let metrics = Arc::new(test_metrics("fault"));
    let mut requests = Vec::new();
    for prompt in ["ab", "cd"] {
        let (job, submitted) = JobSpec::new(prompt, 10).build();
        tx.send(EngineMsg::Generate(Box::new(job))).unwrap();
        requests.push(submitted);
    }
    drop(tx);
    let engine = run_engine_thread(engine, rx, &metrics, &health);
    for request in &requests {
        let GenEvent::Failed(failure) = outcome(request).1 else {
            panic!("every request fails");
        };
        assert!(failure.to_string().contains("device lost"), "{failure}");
    }
    assert_eq!(metrics.requests_errored.load(Ordering::Relaxed), 2);
    assert_eq!(
        health.state(),
        EngineState::Dead(Death::Fault("step: host sync refused: device lost".into()))
    );
    let (_, body) = health_over_http(&health);
    assert_eq!(body["status"], "dead", "{body}");
    assert_eq!(body["cause"], "fault", "{body}");
    drop(engine);
}

/// SC-010, preflight refusal: a step the engine refuses before running fails the requests of that step
/// alone, releases them as failed (no prefix registered) and keeps serving: a request that arrives next
/// completes.
#[test]
fn a_refused_step_fails_its_requests_and_the_engine_keeps_serving() {
    let mut engine = RecordingEngine::new(2).on_step(|step, _| {
        if step == 1 {
            return Err(refused());
        }
        Ok(())
    });
    engine.slots = 2;
    // A second wave: the refused step's rows fail, then a fresh pair is served.
    let (tx, rx) = mpsc::channel();
    let mut first_wave = Vec::new();
    for prompt in ["ab", "cd"] {
        let (job, submitted) = JobSpec::new(prompt, 2).build();
        tx.send(EngineMsg::Generate(Box::new(job))).unwrap();
        first_wave.push(submitted);
    }
    let metrics = test_metrics("refused");
    let thread_rx = rx;
    let tx2 = tx.clone();
    let sender = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(80));
        let (job, submitted) = JobSpec::new("ef", 2).build();
        tx2.send(EngineMsg::Generate(Box::new(job))).unwrap();
        submitted
    });
    drop(tx);
    let exit = run_engine(&mut engine, &thread_rx, &metrics, &EngineHealth::starting());
    let late = sender.join().unwrap();
    assert!(matches!(exit, Exit::Shutdown), "{exit:?}");
    for request in &first_wave {
        let GenEvent::Failed(failure) = outcome(request).1 else {
            panic!("the refused step's requests fail");
        };
        assert!(
            failure.to_string().contains("at least one row"),
            "{failure}"
        );
    }
    assert!(
        matches!(outcome(&late).1, GenEvent::Done(..)),
        "the engine kept serving"
    );
    let released_failed = engine
        .events()
        .iter()
        .filter(|event| {
            matches!(
                event,
                Event::Release {
                    mode: Release::Preempted,
                    ..
                }
            )
        })
        .count();
    assert_eq!(
        released_failed, 2,
        "failed requests release without registering a prefix"
    );
}

/// SC-010, partial state mutation and poisoned-device completion: a faulting step leaves the device
/// poisoned. The loop commits nothing from it and releases nothing afterwards (a release would hand
/// blocks back that the device may still own, and in this fake clears the poison), and the engine is
/// returned to its owner still poisoned. Mutation: release the open sequences on a fault (clear
/// poison on release); the log shows a `Release` and the poison is gone, so the row goes red.
#[test]
fn a_fault_commits_nothing_releases_nothing_and_leaves_the_poison_in_place() {
    let engine = RecordingEngine::new(2).on_step(|step, _| {
        if step == 2 {
            return Err(faulted("the device is poisoned"));
        }
        Ok(())
    });
    let health = EngineHealth::serving_for_test("fake", 2, 64);
    let (tx, rx) = mpsc::channel();
    let mut requests = Vec::new();
    for prompt in ["ab", "cd"] {
        let (job, submitted) = JobSpec::new(prompt, 10).build();
        tx.send(EngineMsg::Generate(Box::new(job))).unwrap();
        requests.push(submitted);
    }
    drop(tx);
    let metrics = test_metrics("poisoned");
    let engine = run_engine_thread(engine, rx, &Arc::new(metrics), &health);
    let events = engine.events();
    let fault_at = events
        .iter()
        .enumerate()
        .filter(|(_, event)| matches!(event, Event::Step(_)))
        .nth(1)
        .map(|(index, _)| index)
        .unwrap();
    assert_eq!(
        events.len(),
        fault_at + 1,
        "nothing is committed or released after the faulting step: {events:?}"
    );
    assert!(engine.poisoned, "the poison stays until the process ends");
    for request in &requests {
        assert!(matches!(outcome(request).1, GenEvent::Failed(_)));
    }
}

/// SC-010, an invalid completion: a step whose results do not match its rows is a fault, and none of its
/// outputs is committed. Mutation: commit the mismatched results; the log shows commits and the row goes
/// red.
#[test]
fn a_step_whose_results_do_not_match_its_rows_is_a_fault_and_commits_nothing() {
    struct Mismatch(RecordingEngine);
    impl ServeEngine for Mismatch {
        type Seq = FakeSeq;
        fn rows(&self) -> usize {
            self.0.rows()
        }
        fn max_seq(&self) -> usize {
            self.0.max_seq()
        }
        fn widest_piece(&self) -> usize {
            self.0.widest_piece()
        }
        fn eos(&self) -> &std::collections::BTreeSet<u32> {
            self.0.eos()
        }
        fn generated_text(
            &self,
            tokens: &[u32],
            gen_start: usize,
        ) -> Result<String, poot_text::TextError> {
            self.0.generated_text(tokens, gen_start)
        }
        fn piece(&self, tokens: &[u32], gen_start: usize) -> Result<String, poot_text::TextError> {
            self.0.piece(tokens, gen_start)
        }
        fn open(&mut self, request: OpenRequest<'_>) -> Result<Opening<FakeSeq>, EngineError> {
            self.0.open(request)
        }
        fn step(
            &mut self,
            rows: &mut [Row<'_, FakeSeq>],
        ) -> Result<Vec<RowResult<FakeSeq>>, EngineError> {
            let mut results = self.0.step(rows)?;
            // The device answers for a sequence the step never ran.
            results[0].seq = FakeSeq(results[0].seq.0 + 100);
            Ok(results)
        }
        fn commit(
            &mut self,
            seq: FakeSeq,
            kept: usize,
            sampler: &mut Sampler,
        ) -> Result<(), EngineError> {
            self.0.commit(seq, kept, sampler)
        }
        fn release(&mut self, seq: FakeSeq, mode: Release) -> Result<PrefixOutcome, EngineError> {
            self.0.release(seq, mode)
        }
        fn encode(&mut self, rows: &[EncodeRow]) -> Result<poot_llm::driver::Encoded, EngineError> {
            self.0.encode(rows)
        }
        fn admin(
            &mut self,
            request: crate::types::AdminRequest,
        ) -> Result<crate::types::AdminReply, crate::types::AdminError> {
            self.0.admin(request)
        }
        fn kv_blocks(&self) -> Option<(usize, usize)> {
            self.0.kv_blocks()
        }
        fn resident_bytes(&self) -> u64 {
            self.0.resident_bytes()
        }
        fn compiles(&self) -> u64 {
            self.0.compiles()
        }
    }
    let mut engine = Mismatch(RecordingEngine::new(1));
    let (job, submitted) = JobSpec::new("ab", 3).build();
    let (tx, rx) = mpsc::channel();
    tx.send(EngineMsg::Generate(Box::new(job))).unwrap();
    drop(tx);
    let metrics = test_metrics("mismatch");
    let exit = run_engine(&mut engine, &rx, &metrics, &EngineHealth::starting());
    assert!(
        matches!(&exit, Exit::Fault(fault) if matches!(fault.cause, EngineError::StepMismatch)),
        "{exit:?}"
    );
    assert!(
        !engine
            .0
            .events()
            .iter()
            .any(|event| matches!(event, Event::Commit { .. })),
        "a mismatched step commits nothing: {:?}",
        engine.0.events()
    );
    assert!(matches!(outcome(&submitted).1, GenEvent::Failed(_)));
}

/// SC-003 on the fake: a streamed and a non-streamed request both complete, each with a terminal event.
/// Mutation: drop the terminal event of a non-streamed request (skip `deliver_done` unless the request
/// streams); the non-streamed request gets no terminal and the row goes red.
#[test]
fn streamed_and_non_streamed_requests_both_end_with_a_terminal_event() {
    let mut engine = RecordingEngine::new(2).picking(|_, committed| vec![committed as u32 + 1]);
    let (_exit, metrics, submitted) = serve(
        &mut engine,
        vec![JobSpec::new("ab", 2).streaming(), JobSpec::new("cd", 2)],
    );
    let (pieces, terminal) = outcome(&submitted[0]);
    assert_eq!(pieces.len(), 2);
    assert!(matches!(terminal, GenEvent::Done(..)));
    let (pieces, terminal) = outcome(&submitted[1]);
    assert!(pieces.is_empty(), "a non-streamed request streams nothing");
    assert!(matches!(terminal, GenEvent::Done(..)));
    assert_eq!(metrics.requests_completed.load(Ordering::Relaxed), 2);
}

/// A release that fails after the request finished: the client still hears the fault (a typed failure
/// naming the release), not a closed reply channel, and the loop stops with that fault. Mutation: return
/// the release error before sending the failure; the reply channel closes with no event and the row goes
/// red.
#[test]
fn a_failed_release_tells_the_client_the_fault_before_the_loop_stops() {
    let mut engine = RecordingEngine::new(1);
    engine.release_error = Some("device lost in release".into());
    let (exit, _metrics, submitted) = serve(&mut engine, vec![JobSpec::new("ab", 1)]);
    assert!(
        matches!(&exit, Exit::Fault(fault) if fault.call == EngineCall::Release
            && fault.to_string().contains("device lost in release")),
        "{exit:?}"
    );
    let GenEvent::Failed(failure) = outcome(&submitted[0]).1 else {
        panic!("the client must receive the failure");
    };
    assert!(
        failure.to_string().contains("device lost in release"),
        "{failure}"
    );
}

/// POOT-1084: an `Encode` step whose device error left the engine intact (`FailureClass::Step`) fails that
/// request alone. A generation queued before it and one queued after both complete, the encode's caller gets
/// the typed failure in its class and `/health` stays `serving`. Mutation: treat every encode error as an
/// engine fault (`Err(Fault)` for `Refused` in `Run::encode`): the later generation fails, the engine is
/// `dead`, and the row goes red.
#[test]
fn an_encode_step_failing_with_the_engine_intact_fails_only_its_request() {
    let engine = RecordingEngine::new(1);
    let mut engine = engine;
    engine.on_encode = Box::new(|_| Err(step_failed("the encode step")));
    let health = EngineHealth::serving_for_test("fake", 1, 64);
    let (tx, rx) = mpsc::channel::<EngineMsg>();
    let metrics = Arc::new(test_metrics("encode-step"));
    let (before, before_events) = JobSpec::new("ab", 2).build();
    tx.send(EngineMsg::Generate(Box::new(before))).unwrap();
    let (reply, encode_reply) = reply_channel();
    tx.send(EngineMsg::Encode(crate::types::EncodeJob {
        rows: vec![EncodeRow {
            ids: vec![1, 2],
            types: Vec::new(),
        }],
        reply,
        cancel: Arc::default(),
    }))
    .unwrap();
    let (after, after_events) = JobSpec::new("cd", 2).build();
    tx.send(EngineMsg::Generate(Box::new(after))).unwrap();
    drop(tx);
    let engine = run_engine_thread(engine, rx, &metrics, &health);

    let failure = encode_reply
        .recv()
        .expect("the encode caller is answered")
        .expect_err("the encode step failed");
    assert_eq!(
        failure.class(),
        poot_llm::driver::error::FailureClass::Step,
        "{failure}"
    );
    for request in [&before_events, &after_events] {
        assert!(
            matches!(outcome(request).1, GenEvent::Done(..)),
            "a generation beside the failed encode completes"
        );
    }
    assert!(
        matches!(health.state(), EngineState::Serving { .. }),
        "{:?}",
        health.state()
    );
    let (status, body) = health_over_http(&health);
    assert!(status.contains("200"), "{status} {body}");
    assert_eq!(body["status"], "serving", "{body}");
    drop(engine);
}

/// POOT-1259: the stall wait starts when the loop takes work on and only progress restarts it: a loop
/// that comes round again with the same work does not. With no work, progress starts no wait.
///
/// Mutations: restart the wait in `work_pending`; start one in `progressed` while there is none.
#[test]
fn only_progress_restarts_the_stall_wait() {
    let health = EngineHealth::starting();
    health.progressed();
    assert_eq!(health.waiting_since_for_test(), None, "no work, no wait");
    health.work_pending();
    let began = health.waiting_since_for_test().expect("work waits");
    std::thread::sleep(Duration::from_millis(2));
    health.work_pending();
    assert_eq!(health.waiting_since_for_test(), Some(began));
    health.progressed();
    assert!(health.waiting_since_for_test() > Some(began));
    health.idle();
    assert_eq!(health.waiting_since_for_test(), None);
}

/// POOT-1259 / POOT-1699: an encode step, a generation step and an administration operation each restart
/// the stall wait *after* they return, never before. One encode job, one administration job and one
/// two-step generation job are queued: iteration 1 runs the encode job, opens the generation job and runs
/// step 1; iteration 2 runs the administration job and then step 2. Each call sleeps 5 ms and records its
/// completion instant after the sleep, and the call that runs next checks `waiting_since` before its own
/// `progressed` runs.
///
/// Mutations: drop `progressed` after `ServeEngine::encode` or `ServeEngine::admin`, or move `progressed`
/// before `ServeEngine::encode` or `ServeEngine::admin`; the following call observes a `waiting_since`
/// earlier than the preceding call's completion instant.
#[test]
fn an_encode_step_and_an_administration_operation_restart_the_stall_wait() {
    /// `(call, when the wait it found began, when it finished)`.
    type Calls = Arc<Mutex<Vec<(&'static str, Instant, Instant)>>>;
    fn note(health: &EngineHealth, calls: &Calls, call: &'static str) {
        let since = health.waiting_since_for_test().expect("a queued job waits");
        // Sleep before recording completion, so moving `progressed` before this call leaves `waiting_since`
        // strictly earlier than `finished`.
        std::thread::sleep(Duration::from_millis(5));
        let finished = Instant::now();
        calls.lock().unwrap().push((call, since, finished));
    }
    let health = EngineHealth::serving_for_test("fake", 1, 64);
    let calls = Calls::default();
    let mut engine = RecordingEngine::new(1).on_step({
        let (health, calls) = (health.clone(), Arc::clone(&calls));
        move |_, _| {
            note(&health, &calls, "step");
            Ok(())
        }
    });
    engine.on_encode = {
        let (health, calls) = (health.clone(), Arc::clone(&calls));
        Box::new(move |_| {
            note(&health, &calls, "encode");
            Err(refused())
        })
    };
    engine.on_admin = {
        let (health, calls) = (health.clone(), Arc::clone(&calls));
        Box::new(move || note(&health, &calls, "admin"))
    };
    let (tx, rx) = mpsc::channel::<EngineMsg>();
    let (encode_reply, _encode_answer) = reply_channel();
    tx.send(EngineMsg::Encode(crate::types::EncodeJob {
        rows: vec![EncodeRow {
            ids: vec![1],
            types: Vec::new(),
        }],
        reply: encode_reply,
        cancel: Arc::default(),
    }))
    .unwrap();
    let (admin_reply, _admin_answer) = mpsc::channel();
    tx.send(EngineMsg::Admin(crate::types::AdminJob {
        request: crate::types::AdminRequest::List,
        reply: admin_reply,
    }))
    .unwrap();
    let (gen_job, gen_submitted) = JobSpec::new("ab", 2).build();
    tx.send(EngineMsg::Generate(Box::new(gen_job))).unwrap();
    drop(tx);
    let metrics = test_metrics("progress-after-calls");
    let exit = run_engine(&mut engine, &rx, &metrics, &health);
    assert!(matches!(exit, Exit::Shutdown), "{exit:?}");
    assert!(matches!(outcome(&gen_submitted).1, GenEvent::Done(..)));
    let calls = calls.lock().unwrap().clone();
    let order: Vec<&str> = calls.iter().map(|&(call, ..)| call).collect();
    assert_eq!(order, ["encode", "step", "admin", "step"]);
    for pair in calls.windows(2) {
        let [(before, _, finished), (after, since, _)] = pair else {
            unreachable!("windows of two")
        };
        assert!(
            since >= finished,
            "the {after} call's wait began before the {before} call before it finished"
        );
    }
}

/// POOT-1259: what the prepared engine already holds is published when the loop starts, before any
/// request.
///
/// Mutation: no `refresh_gauges` at the top of `Scheduler::run`; the device bytes read 0.
#[test]
fn the_loop_publishes_what_the_engine_holds_before_any_request() {
    let mut engine = RecordingEngine::new(1);
    let (tx, rx) = mpsc::channel::<EngineMsg>();
    drop(tx);
    let metrics = test_metrics("startup-gauges");
    let exit = run_engine(&mut engine, &rx, &metrics, &EngineHealth::starting());
    assert!(matches!(exit, Exit::Shutdown), "{exit:?}");
    assert_eq!(
        metrics.cache.gpu_vram_used_bytes.load(Ordering::Relaxed),
        1024,
        "the bytes the fake engine holds"
    );
}

/// What the loop publishes with nothing running: no sequence holds a row and no KV block is used.
fn assert_idle_gauges(metrics: &Metrics) {
    assert_eq!(
        (
            metrics.batch_size.load(Ordering::Relaxed),
            metrics.cache.kv_used_blocks.load(Ordering::Relaxed),
        ),
        (0, 0),
        "(batch_size, kv_cache_blocks_used) of an idle engine"
    );
}

/// POOT-1259: a step refused after one that ran fails its request and releases its sequence with no
/// later step, and the loop publishes the released row and blocks.
///
/// Mutation: publish the gauges only after a completed step (no `refresh_gauges` in `fail_slot`); the
/// idle engine still reads one sequence and one block.
#[test]
fn a_refused_step_leaves_no_sequence_and_no_kv_block_published() {
    let mut engine = RecordingEngine::new(1).on_step(|step, _| {
        if step == 2 {
            return Err(refused());
        }
        Ok(())
    });
    let (exit, metrics, submitted) = serve(&mut engine, vec![JobSpec::new("ab", 4)]);
    assert!(matches!(exit, Exit::Shutdown), "{exit:?}");
    assert!(matches!(outcome(&submitted[0]).1, GenEvent::Failed(_)));
    assert_idle_gauges(&metrics);
}

/// POOT-1259: a cancel that leaves no work releases its sequence between steps, and the loop publishes
/// the released row and blocks though no step follows.
///
/// Mutation: no `refresh_gauges` in `finish`; the idle engine still reads one sequence and one block.
#[test]
fn a_cancel_that_leaves_no_work_leaves_no_sequence_and_no_kv_block_published() {
    let (job, submitted) = JobSpec::new("ab", 1000).build();
    let cancel = Arc::clone(&submitted.cancel);
    let mut engine = RecordingEngine::new(1).on_step(move |step, _| {
        if step == 2 {
            cancel.store(true, Ordering::SeqCst);
        }
        Ok(())
    });
    let (tx, rx) = mpsc::channel();
    tx.send(EngineMsg::Generate(Box::new(job))).unwrap();
    drop(tx);
    let metrics = test_metrics("cancel-gauges");
    let exit = run_engine(&mut engine, &rx, &metrics, &EngineHealth::starting());
    assert!(matches!(exit, Exit::Shutdown), "{exit:?}");
    assert_eq!(metrics.requests_cancelled.load(Ordering::Relaxed), 1);
    assert_idle_gauges(&metrics);
}

/// `GET /health` until its body's `status` is `wanted`, for at most 60 s.
fn health_reaches(health: &EngineHealth, wanted: &str) -> (String, serde_json::Value) {
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        let (status, body) = health_over_http(health);
        if body["status"] == wanted {
            return (status, body);
        }
        assert!(
            Instant::now() < deadline,
            "/health never read {wanted}: {status} {body}"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// POOT-1259 SC-002: the engine's step stops returning, as a hung device call does, with a second job
/// queued behind it. The thread is alive, and `/health` still turns 503 `stalled` once the stall
/// timeout passes with no completed step, with the plan's facts. A reader with a longer timeout still
/// reads `serving`, so the timeout is what decides. Once the step returns the loop works through both
/// jobs and `/health` is `serving` again, and an engine with no work stays so however long it idles.
///
/// Mutation: report liveness only (answer `serving` whatever `EngineHealth::stalled` says); `/health`
/// never reads `stalled` and the row goes red.
#[test]
fn a_step_that_never_returns_turns_health_stalled_while_a_job_is_queued() {
    const STALL: Duration = Duration::from_millis(200);
    let (blocked_tx, blocked_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel::<()>();
    let engine = RecordingEngine::new(1).on_step(move |step, _| {
        if step == 2 {
            blocked_tx.send(()).expect("the row waits for the block");
            let _ = release_rx.recv_timeout(Duration::from_secs(120));
        }
        Ok(())
    });
    let health = EngineHealth::serving_for_test("fake", 1, 64).with_stall_timeout(STALL);
    let (tx, rx) = mpsc::channel::<EngineMsg>();
    let metrics = Arc::new(test_metrics("stalled"));
    let (running, running_events) = JobSpec::new("ab", 4).build();
    let (queued, queued_events) = JobSpec::new("cd", 4).build();
    tx.send(EngineMsg::Generate(Box::new(running))).unwrap();
    tx.send(EngineMsg::Generate(Box::new(queued))).unwrap();
    let thread = {
        let (metrics, health) = (Arc::clone(&metrics), health.clone());
        std::thread::spawn(move || run_engine_thread(engine, rx, &metrics, &health))
    };
    blocked_rx
        .recv_timeout(Duration::from_secs(60))
        .expect("the engine reached its second step");

    let (status, body) = health_reaches(&health, "stalled");
    assert_eq!(status, "HTTP/1.1 503 Service Unavailable", "{body}");
    assert_eq!(body["engine_loaded"], true, "{body}");
    assert_eq!(body["backend"], "fake", "{body}");
    assert_eq!(body["rows"], 1, "{body}");
    assert!(body["seconds_without_progress"].is_u64(), "{body}");
    let patient = health.clone().with_stall_timeout(Duration::from_secs(3600));
    let (status, body) = health_over_http(&patient);
    assert_eq!(status, "HTTP/1.1 200 OK", "{body}");
    assert_eq!(body["status"], "serving", "{body}");

    release_tx.send(()).expect("the step waits");
    for request in [&running_events, &queued_events] {
        let deadline = Instant::now() + Duration::from_secs(60);
        loop {
            match request.replies.recv_timeout(Duration::from_secs(60)) {
                Ok(GenEvent::Done(..)) => break,
                Ok(_) => assert!(Instant::now() < deadline, "the request never finished"),
                Err(error) => panic!("the request did not finish: {error}"),
            }
        }
    }
    let (status, body) = health_reaches(&health, "serving");
    assert_eq!(status, "HTTP/1.1 200 OK", "{body}");
    // The loop is alive and has nothing to do: no step is awaited.
    std::thread::sleep(STALL * 3);
    assert_eq!(health.stalled(), None, "an idle engine is not stalled");
    drop(tx);
    thread.join().expect("the loop ends once the queue closes");
}

/// POOT-1259: a loop that keeps completing steps is not stalled, however long its work takes in all.
/// Sixty steps of 25 ms run for several times the 600 ms stall timeout.
///
/// Mutation: drop the `progressed` call after `ServeEngine::step`; the wait that began when the job
/// arrived is never restarted, and the loop reads stalled while it steps.
#[test]
fn a_loop_that_completes_steps_is_not_stalled_however_long_its_work_runs() {
    const STALL: Duration = Duration::from_millis(600);
    let engine = RecordingEngine::new(1).on_step(|_, _| {
        std::thread::sleep(Duration::from_millis(25));
        Ok(())
    });
    let health = EngineHealth::serving_for_test("fake", 1, 64).with_stall_timeout(STALL);
    let (tx, rx) = mpsc::channel::<EngineMsg>();
    let metrics = Arc::new(test_metrics("progressing"));
    let (job, submitted) = JobSpec::new("ab", 60).build();
    tx.send(EngineMsg::Generate(Box::new(job))).unwrap();
    drop(tx);
    let started = Instant::now();
    let thread = {
        let (metrics, health) = (Arc::clone(&metrics), health.clone());
        std::thread::spawn(move || run_engine_thread(engine, rx, &metrics, &health))
    };
    while !thread.is_finished() {
        let stalled = health.stalled();
        assert_eq!(stalled, None, "a stepping loop read as stalled");
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(
        started.elapsed() > STALL * 2,
        "the work outlasted the stall timeout: {:?}",
        started.elapsed()
    );
    assert!(matches!(outcome(&submitted).1, GenEvent::Done(..)));
    thread.join().expect("the loop ends once the work is done");
}

/// After an engine fault (a faulting step, a failed release in `fail_slot`, or a panicking step), no
/// sequence holds a decode slot of a running loop: `poot_batch_size` is reset to 0 before any terminal
/// failure event is sent (and before `/health` turns `dead` on a panic), while `kv_used_blocks` keeps
/// reporting the unreleased KV blocks.
///
/// Mutations: omit the gauge refresh / `batch_size` reset in `fail_everything`, in `fail_slot` when
/// `release` fails, or on panic in `run_engine_thread`; `batch_size` keeps its pre-fault non-zero count.
#[test]
fn an_engine_fault_resets_batch_size_to_zero() {
    // 1. A faulting step after step 1 published `batch_size == 2`: `fail_everything` resets `batch_size`
    //    to 0 before sending any failure event, while `kv_used_blocks` keeps the 2 unreleased blocks.
    {
        terminal_delivery_probe::reset();
        let mut engine = RecordingEngine::new(2).on_step(|step, _| {
            if step == 2 {
                return Err(faulted("device lost"));
            }
            Ok(())
        });
        let (exit, metrics, submitted) = serve(
            &mut engine,
            vec![JobSpec::new("ab", 4), JobSpec::new("cd", 4)],
        );
        assert!(matches!(exit, Exit::Fault(_)), "{exit:?}");
        for req in &submitted {
            assert!(matches!(outcome(req).1, GenEvent::Failed(_)));
        }
        let failures = terminal_delivery_probe::failures();
        assert_eq!(failures.len(), 2);
        assert_eq!(
            failures.iter().map(|s| s.batch_size).collect::<Vec<_>>(),
            vec![0, 0],
            "fail_everything resets batch_size before delivering any Failed event"
        );
        assert_eq!(
            failures
                .iter()
                .map(|s| s.kv_used_blocks)
                .collect::<Vec<_>>(),
            vec![2, 2],
            "nothing was released on a fault, so KV blocks stay counted"
        );
        assert_eq!(metrics.batch_size.load(Ordering::Relaxed), 0);
        assert_eq!(metrics.cache.kv_used_blocks.load(Ordering::Relaxed), 2);
    }

    // 2. Step 2 is refused (`fail_slot`) after step 1 published `batch_size == 2`, and `release` itself
    //    faults inside `fail_slot`: `batch_size` is 0 at the failure delivery of both slots and after exit.
    {
        terminal_delivery_probe::reset();
        let mut engine = RecordingEngine::new(2).on_step(|step, _| {
            if step == 2 {
                return Err(refused());
            }
            Ok(())
        });
        engine.release_error = Some("release faulted".into());
        let (exit, metrics, submitted) = serve(
            &mut engine,
            vec![JobSpec::new("ab", 4), JobSpec::new("cd", 4)],
        );
        assert!(
            matches!(&exit, Exit::Fault(fault) if fault.call == EngineCall::Release),
            "{exit:?}"
        );
        for req in &submitted {
            assert!(matches!(outcome(req).1, GenEvent::Failed(_)));
        }
        let failures = terminal_delivery_probe::failures();
        assert_eq!(failures.len(), 2);
        assert_eq!(
            failures.iter().map(|s| s.batch_size).collect::<Vec<_>>(),
            vec![0, 0],
            "a failed release in fail_slot resets batch_size before delivering Failed"
        );
        assert_eq!(metrics.batch_size.load(Ordering::Relaxed), 0);
        assert_eq!(metrics.cache.kv_used_blocks.load(Ordering::Relaxed), 2);
    }

    // 3. Step 2 panics after step 1 published `batch_size == 1`: `run_engine_thread` resets `batch_size`
    //    to 0 before publishing `Dead(Panicked)`.
    {
        let engine = RecordingEngine::new(1).on_step(|step, _| {
            if step == 2 {
                panic!("step panicked");
            }
            Ok(())
        });
        let health = EngineHealth::serving_for_test("fake", 1, 64);
        let (tx, rx) = mpsc::channel::<EngineMsg>();
        let metrics = Arc::new(test_metrics("panic-batch-size"));
        let (job, submitted) = JobSpec::new("ab", 4).build();
        tx.send(EngineMsg::Generate(Box::new(job))).unwrap();
        drop(tx);
        let engine = run_engine_thread(engine, rx, &metrics, &health);
        assert!(matches!(
            health.state(),
            EngineState::Dead(Death::Panicked(_))
        ));
        assert!(submitted.replies.recv().is_err());
        assert_eq!(
            metrics.batch_size.load(Ordering::Relaxed),
            0,
            "a panicked engine loop leaves batch_size at 0"
        );
        drop(engine);
    }
}

/// POOT-1661: when the engine publishes `max_chain >= 2`, `Scheduler::step` dispatches
/// `Work::Chain { steps }` sized to `min(max_chain, min_remaining)` whenever every scheduled row
/// is decoding with a chainable sampler, shrinks to `remaining` near `max_new`, and falls back to
/// `Work::Decode` when only 1 token remains or when any row has prefill work, a guided constraint,
/// or logprobs.
///
/// Mutations: ignore `remaining` in `chain_steps` (emits `Chain { steps: 4 }` when only 1 or 3
/// tokens remain); drop the guided or logprobs check in `chain_steps` (emits `Chain` for a guided
/// or logprobs row).
#[test]
fn chained_decode_shrinks_to_remaining_and_falls_back_for_prefill_guided_and_logprobs() {
    let nz = |n| NonZeroUsize::new(n).unwrap();
    let step_works = |events: &[Event]| -> Vec<Vec<Work>> {
        events
            .iter()
            .filter_map(|e| match e {
                Event::Step(rows) => Some(rows.iter().map(|&(_, work)| work).collect()),
                _ => None,
            })
            .collect()
    };

    // 1. Single request, `max_new = 10`, `max_chain = 4`:
    //    Prefill (1 token) -> Chain(4) -> Chain(4) -> Decode(1 remaining).
    {
        let mut engine = RecordingEngine::new(1).picking(|_, at| vec![10 + at as u32]);
        engine.max_chain = Some(nz(4));
        let (_, _, submitted) = serve(&mut engine, vec![JobSpec::new("ab", 10)]);
        let (_, event) = outcome(&submitted[0]);
        let GenEvent::Done(done) = event else {
            panic!("expected Done");
        };
        assert_eq!(done.tokens, (10..20).collect::<Vec<_>>());
        assert_eq!(
            step_works(&engine.events()),
            vec![
                vec![Work::Prefill { upto: 2 }],
                vec![Work::Chain { steps: nz(4) }],
                vec![Work::Chain { steps: nz(4) }],
                vec![Work::Decode],
            ]
        );
    }

    // 2. Remaining < max_chain shrinks cleanly (`max_new = 4`: Prefill 1, then Chain(3)).
    {
        let mut engine = RecordingEngine::new(1).picking(|_, at| vec![20 + at as u32]);
        engine.max_chain = Some(nz(4));
        let (_, _, submitted) = serve(&mut engine, vec![JobSpec::new("ab", 4)]);
        let GenEvent::Done(done) = outcome(&submitted[0]).1 else {
            panic!("expected Done");
        };
        assert_eq!(done.tokens, vec![20, 21, 22, 23]);
        assert_eq!(
            step_works(&engine.events()),
            vec![
                vec![Work::Prefill { upto: 2 }],
                vec![Work::Chain { steps: nz(3) }],
            ]
        );
    }

    // 3. Logprobs row alone and mixed with a plain row both fall back to `Work::Decode`.
    {
        let mut engine = RecordingEngine::new(2).picking(|_, at| vec![30 + at as u32]);
        engine.max_chain = Some(nz(4));
        let (_, _, submitted) = serve(
            &mut engine,
            vec![
                JobSpec::new("ab", 4),
                JobSpec::new("cd", 4).with_sampler(Sampler::greedy().with_logprobs(2)),
            ],
        );
        let GenEvent::Done(plain) = outcome(&submitted[0]).1 else {
            panic!("expected Done");
        };
        let GenEvent::Done(with_lp) = outcome(&submitted[1]).1 else {
            panic!("expected Done");
        };
        assert_eq!(plain.tokens, vec![30, 31, 32, 33]);
        assert_eq!(with_lp.logprobs.len(), 4);
        assert!(
            step_works(&engine.events())
                .into_iter()
                .flatten()
                .all(|w| !matches!(w, Work::Chain { .. })),
            "logprobs row prevents chaining in the batch"
        );
    }

    // 4. Guided row mixed with a plain row falls back to `Work::Decode`.
    {
        let constraint = tiny_model()
            .text()
            .build_choice_constraint(&["c".to_string()])
            .expect("choice constraint");
        let mut engine = RecordingEngine::new(2).picking(|_, at| vec![40 + at as u32]);
        engine.max_chain = Some(nz(4));
        let (_, _, submitted) = serve(
            &mut engine,
            vec![
                JobSpec::new("ab", 4),
                JobSpec::new("cd", 4).with_sampler(Sampler::greedy().with_constraint(constraint)),
            ],
        );
        assert!(matches!(outcome(&submitted[0]).1, GenEvent::Done(_)));
        assert!(matches!(outcome(&submitted[1]).1, GenEvent::Done(_)));
        assert!(
            step_works(&engine.events())
                .into_iter()
                .flatten()
                .all(|w| !matches!(w, Work::Chain { .. })),
            "guided row prevents chaining in the batch"
        );
    }

    // 5. Mixed prefill + decode batch falls back until all rows are decoding, then chains.
    {
        let mut engine = RecordingEngine::new(2).picking(|_, at| vec![50 + at as u32]);
        engine.widest = 2;
        engine.max_chain = Some(nz(4));
        let (_, _, submitted) = serve(
            &mut engine,
            vec![JobSpec::new("ab", 6), JobSpec::new("abcdef", 6)],
        );
        assert!(matches!(outcome(&submitted[0]).1, GenEvent::Done(_)));
        assert!(matches!(outcome(&submitted[1]).1, GenEvent::Done(_)));
        let steps = step_works(&engine.events());
        assert!(
            steps.iter().any(|row_works| row_works
                .iter()
                .any(|w| matches!(w, Work::Prefill { .. }))
                && row_works.iter().any(|w| matches!(w, Work::Decode))),
            "while row 2 prefills, row 1 decodes unchained: {steps:?}"
        );
        assert!(
            steps.iter().any(|row_works| row_works.len() == 2
                && row_works.iter().all(|w| matches!(w, Work::Chain { .. }))),
            "once both rows decode, the batch chains: {steps:?}"
        );
    }
}

/// POOT-1661: EOS and stop strings arriving mid-chain stop immediately, stream only kept pieces,
/// commit only the kept prefix, and never emit tokens past the terminator.
#[test]
fn chained_decode_truncates_on_stop_sequence_and_eos_mid_chain() {
    let nz = |n| NonZeroUsize::new(n).unwrap();

    // 1. EOS at index 2 inside a 4-token chain (`[10]` from prefill, then `[11, 99, 13, 14]`).
    {
        let mut engine = RecordingEngine::new(1).picking(|_, at| match at {
            0 => vec![10],
            1 => vec![11],
            2 => vec![99], // EOS
            3 => vec![13],
            _ => vec![14],
        });
        engine.max_chain = Some(nz(4));
        let (_, _, submitted) = serve(&mut engine, vec![JobSpec::new("ab", 10).streaming()]);
        let (pieces, event) = outcome(&submitted[0]);
        let GenEvent::Done(done) = event else {
            panic!("expected Done");
        };
        assert_eq!(done.finish, FinishReason::Eos);
        assert_eq!(done.tokens, vec![10, 11]);
        assert_eq!(pieces, vec!["<10>", "<11>"]);
        let commits: Vec<usize> = engine
            .events()
            .into_iter()
            .filter_map(|e| match e {
                Event::Commit { kept, .. } => Some(kept),
                _ => None,
            })
            .collect();
        assert_eq!(
            commits,
            vec![1, 1],
            "chain committed only the 1 token before EOS"
        );
    }

    // 2. Stop string `<12><13>` mid-chain (`[10]` from prefill, then `[11, 12, 13, 14]`).
    {
        let mut engine = RecordingEngine::new(1).picking(|_, at| vec![10 + at as u32]);
        engine.max_chain = Some(nz(4));
        let (_, _, submitted) = serve(
            &mut engine,
            vec![JobSpec::new("ab", 10).stop("<12><13>").streaming()],
        );
        let (pieces, event) = outcome(&submitted[0]);
        let GenEvent::Done(done) = event else {
            panic!("expected Done");
        };
        assert_eq!(done.finish, FinishReason::Stop);
        assert_eq!(done.tokens, vec![10, 11, 12, 13]);
        assert_eq!(done.text, "<10><11>");
        assert_eq!(pieces.concat(), "<10><11>");
        let commits: Vec<usize> = engine
            .events()
            .into_iter()
            .filter_map(|e| match e {
                Event::Commit { kept, .. } => Some(kept),
                _ => None,
            })
            .collect();
        assert_eq!(
            commits,
            vec![1, 3],
            "chain committed 3 tokens up through the stop string and dropped token 14"
        );
    }
}
