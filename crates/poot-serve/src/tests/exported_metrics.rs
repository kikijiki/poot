//! The writers of the series that truly read zero after one served request (POOT-1259 SC-001):
//! each is driven off zero by the production loop over the recording fake.

use std::collections::BTreeSet;

use poot_llm::driver::speculate::NotSpeculated;

use super::exposition::{ZERO_AFTER_ONE_REQUEST, series};
use super::*;
use crate::handlers::{handle_completion, handle_embeddings};
use crate::metrics::InFlight;

/// The series of `metrics`'s exposition that read non-zero now.
fn nonzero(metrics: &Metrics) -> BTreeSet<String> {
    series(&metrics.prometheus())
        .into_iter()
        .filter(|(_, value)| *value != 0.0)
        .map(|(name, _)| name)
        .collect()
}

/// Two requests over one row, scraped while the first decodes and the second waits, then a third over
/// the same prompt: the running gauges, the paged pool's use, the prefix cache and verified drafts.
fn running_requests_and_a_reused_prefix() -> BTreeSet<String> {
    let (blocked_tx, blocked_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel::<()>();
    let mut engine = RecordingEngine::new(1).on_step(move |step, _| {
        // The prompt fits one prefill piece of 8 tokens in two steps, so step 3 follows a step whose
        // gauges are already published.
        if step == 3 {
            blocked_tx.send(()).expect("the row waits for the block");
            let _ = release_rx.recv_timeout(Duration::from_secs(60));
        }
        Ok(())
    });
    engine.speculation = Some(RowSpeculation::Verified {
        proposed: 3,
        accepted: 2,
    });
    let metrics = test_metrics("true-zeros");
    // The pool's size is startup's to write (the served row reads it); the fake's pool has 8 blocks.
    metrics.cache.kv_total_blocks.store(8, Ordering::Relaxed);
    let metrics = Arc::new(metrics);
    let (served, thread) = serve_with_fake(engine, tiny_model(), &metrics);
    let request: CompletionReq = request_of(format!(
        r#"{{"prompt":"{}","max_tokens":4}}"#,
        "a".repeat(12)
    ));
    let complete = || {
        handle_completion(&served, &metrics, &request, &|| false).expect("served");
    };
    let mut written = std::thread::scope(|scope| {
        let requests = [scope.spawn(complete), scope.spawn(complete)];
        blocked_rx
            .recv_timeout(Duration::from_secs(60))
            .expect("the engine reached its third step");
        let deadline = Instant::now() + Duration::from_secs(60);
        while metrics.inflight.load(Ordering::Relaxed) < 2 {
            assert!(Instant::now() < deadline, "both handlers are in flight");
            std::thread::yield_now();
        }
        // The second handler enters `InFlight` before tokenizing and calling `submit`; wait briefly for
        // its job to reach the queue without turning an unwritten-series mutation into a 60 s hang.
        let queue_wait = Instant::now() + Duration::from_secs(1);
        while metrics.queue_depth() == 0 && Instant::now() < queue_wait {
            std::thread::yield_now();
        }
        let mid_flight = nonzero(&metrics);
        release_tx.send(()).expect("the engine waits");
        for request in requests {
            request.join().expect("a request thread");
        }
        mid_flight
    });
    complete();
    thread.finish(served);
    written.extend(nonzero(&metrics));
    written
}

/// A request cancelled before it opens, and one whose step is refused.
fn a_cancelled_and_an_errored_request() -> BTreeSet<String> {
    let mut engine = RecordingEngine::new(1).on_step(|_, _| Err(refused()));
    let (cancelled, submitted) = JobSpec::new("ab", 4).build();
    submitted.cancel.store(true, Ordering::SeqCst);
    let (errored, _kept) = JobSpec::new("cd", 4).build();
    let (tx, rx) = mpsc::channel();
    tx.send(EngineMsg::Generate(Box::new(cancelled))).unwrap();
    tx.send(EngineMsg::Generate(Box::new(errored))).unwrap();
    drop(tx);
    let metrics = test_metrics("cancelled-errored");
    let exit = run_engine(&mut engine, &rx, &metrics, &EngineHealth::starting());
    assert!(matches!(exit, Exit::Shutdown), "{exit:?}");
    nonzero(&metrics)
}

/// Decode rows a draft policy could not speculate on.
fn skipped_speculation() -> BTreeSet<String> {
    let mut engine = RecordingEngine::new(1);
    engine.speculation = Some(RowSpeculation::NotSpeculated(NotSpeculated::Sampler));
    let (_, metrics, _kept) = serve(&mut engine, vec![JobSpec::new("ab", 4)]);
    nonzero(&metrics)
}

/// Every series `after_one_served_request_every_exported_series_is_counted_or_a_true_zero` lets read
/// zero has a writer: it reads non-zero once its event happens. A series nothing writes cannot be added
/// to that list.
///
/// Mutation: drop `record_terminal_failure`'s increment; `poot_requests_errored_total` is never
/// written and the row names it.
#[test]
fn every_series_that_reads_zero_is_written_when_its_event_happens() {
    let mut written = running_requests_and_a_reused_prefix();
    written.extend(a_cancelled_and_an_errored_request());
    written.extend(skipped_speculation());
    let unwritten: Vec<&str> = ZERO_AFTER_ONE_REQUEST
        .into_iter()
        .filter(|name| !written.contains(*name))
        .collect();
    assert!(unwritten.is_empty(), "no event wrote {unwritten:?}");
}

/// POOT-1697: one `n = 4` generation request submits four jobs while holding a single `InFlight`
/// guard. When only one decode slot can open at a time, `poot_queue_depth` reads `3` while the first
/// choice runs, then `2`, `1`, and `0` as each remaining choice acquires the slot, both through
/// `handle_completion` (`rows = 4, slots = 1`) and through `lifecycle::submit` on a one-row engine.
///
/// Mutation: derive `queue_depth` as `inflight.saturating_sub(batch_size)`; `inflight` is 1 while
/// `batch_size` is 1, so waiting choices read 0 and the row goes red.
#[test]
fn queue_depth_counts_waiting_choices_of_a_multi_choice_request() {
    let model = tiny_model();

    // 1. Full HTTP completion handler (`n = 4` passes `check_choices` on 4 rows; KV room opens 1 slot).
    {
        let metrics = Arc::new(test_metrics("n4-handler"));
        let step_metrics = Arc::clone(&metrics);
        let observed = Arc::new(Mutex::new(Vec::new()));
        let step_observed = Arc::clone(&observed);
        let (all_sent_tx, all_sent_rx) = mpsc::channel();
        let mut engine = RecordingEngine::new(4).on_step(move |step, rows| {
            if step == 1 {
                // Wait until `submit` has finished all four `tx.send` calls and entered its reply poll.
                let _ = all_sent_rx.recv_timeout(Duration::from_secs(60));
            }
            assert_eq!(rows.len(), 1, "only one sequence slot can open at once");
            let prom = series(&step_metrics.prometheus())["poot_queue_depth"] as u64;
            let json: serde_json::Value =
                serde_json::from_str(&step_metrics.json()).expect("metrics json");
            step_observed.lock().unwrap().push((
                rows[0].0,
                step_metrics.inflight.load(Ordering::Relaxed),
                step_metrics.queue_depth(),
                prom,
                json["queue_depth"].as_u64().expect("json queue_depth"),
            ));
            Ok(())
        });
        engine.slots = 1;
        let (served, thread) = serve_with_fake(engine, Arc::clone(&model), &metrics);
        let req: CompletionReq = request_of(r#"{"prompt":"a","max_tokens":2,"n":4}"#);
        let signalled = AtomicBool::new(false);
        handle_completion(&served, &metrics, &req, &|| {
            if !signalled.swap(true, Ordering::SeqCst) {
                let _ = all_sent_tx.send(());
            }
            false
        })
        .expect("n=4 completion succeeds");
        thread.finish(served);

        let steps = observed.lock().unwrap().clone();
        assert_eq!(
            steps,
            vec![
                (1, 1, 3, 3, 3),
                (1, 1, 3, 3, 3),
                (2, 1, 2, 2, 2),
                (2, 1, 2, 2, 2),
                (3, 1, 1, 1, 1),
                (3, 1, 1, 1, 1),
                (4, 1, 0, 0, 0),
                (4, 1, 0, 0, 0),
            ],
            "waiting choices drop 3 -> 2 -> 1 -> 0 across the four sequences"
        );
        assert_eq!(metrics.queue_depth(), 0);
        assert_eq!(metrics.inflight.load(Ordering::Relaxed), 0);
    }

    // 2. Direct `InFlight::enter` + `lifecycle::submit` of 4 choices on a 1-row (`rows = 1`) engine.
    {
        let metrics = Arc::new(test_metrics("n4-one-row"));
        let step_metrics = Arc::clone(&metrics);
        let observed = Arc::new(Mutex::new(Vec::new()));
        let step_observed = Arc::clone(&observed);
        let (all_sent_tx, all_sent_rx) = mpsc::channel();
        let engine = RecordingEngine::new(1).on_step(move |step, rows| {
            if step == 1 {
                let _ = all_sent_rx.recv_timeout(Duration::from_secs(60));
            }
            assert_eq!(rows.len(), 1);
            step_observed
                .lock()
                .unwrap()
                .push((rows[0].0, step_metrics.queue_depth()));
            Ok(())
        });
        let (served, thread) = serve_with_fake(engine, model, &metrics);
        {
            let _inflight = InFlight::enter(&metrics);
            let requests = (0..4)
                .map(|_| generation_request("a", 2, false))
                .collect::<Vec<_>>();
            let signalled = AtomicBool::new(false);
            let completions = submit(
                &served.engine,
                &metrics,
                TEST_QUEUE_WAIT,
                requests,
                &|| {
                    if !signalled.swap(true, Ordering::SeqCst) {
                        let _ = all_sent_tx.send(());
                    }
                    false
                },
                |_, _, _| GenerationControl::Continue(()),
            )
            .expect("four choices complete sequentially on one row");
            assert_eq!(completions.len(), 4);
        }
        thread.finish(served);

        assert_eq!(
            *observed.lock().unwrap(),
            vec![
                (1, 3),
                (1, 3),
                (2, 2),
                (2, 2),
                (3, 1),
                (3, 1),
                (4, 0),
                (4, 0),
            ]
        );
        assert_eq!(metrics.queue_depth(), 0);
    }
}

/// POOT-1697: encode jobs (`/v1/embeddings`, `/v1/rerank`) never acquire a decode slot, so neither a
/// running encode step nor a second encode request queued behind it contributes to `poot_queue_depth`
/// even while `poot_inflight_requests` counts both.
///
/// Mutation: derive `queue_depth` as `inflight.saturating_sub(batch_size)`; `batch_size` is 0 while
/// `inflight` is 1 and then 2, so `poot_queue_depth` reads 1 and 2 and the row goes red.
#[test]
fn running_and_queued_embeddings_requests_report_zero_queue_depth() {
    let model = encoder_routes::encoder_handle(None);
    let metrics = Arc::new(test_metrics("encode-queue-depth"));
    let (entered_tx, entered_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel::<()>();
    let first_call = AtomicBool::new(true);
    let mut fake = RecordingEngine::new(8);
    fake.on_encode = Box::new(move |rows| {
        if first_call.swap(false, Ordering::SeqCst) {
            entered_tx.send(()).expect("notify encode started");
            let _ = release_rx.recv_timeout(Duration::from_secs(60));
        }
        Ok(poot_llm::driver::Encoded {
            width: 2,
            rows: rows
                .iter()
                .map(|row| row.ids.iter().flat_map(|_| [3.0, 4.0]).collect())
                .collect(),
        })
    });
    let (served, thread) = serve_with_fake(fake, model, &metrics);
    let body = r#"{"input":["w1 w2","w3"]}"#;
    let (queued_tx, queued_rx) = mpsc::channel();
    let signalled = AtomicBool::new(false);

    std::thread::scope(|scope| {
        let release_tx = release_tx;
        let first = scope.spawn(|| {
            handle_embeddings(&served, &metrics, body, &|| false).expect("first embeddings ok")
        });
        entered_rx
            .recv_timeout(Duration::from_secs(60))
            .expect("first embeddings entered ServeEngine::encode");

        assert_eq!(metrics.inflight.load(Ordering::Relaxed), 1);
        assert_eq!(metrics.queue_depth(), 0);
        assert_eq!(series(&metrics.prometheus())["poot_queue_depth"], 0.0);
        let json: serde_json::Value = serde_json::from_str(&metrics.json()).expect("metrics json");
        assert_eq!(json["queue_depth"], 0);

        // Queue a second embeddings request behind the blocked first one: `client_gone` runs inside
        // `submit_encode` only after `EngineMsg::Encode` is in the engine channel.
        let second = scope.spawn(|| {
            handle_embeddings(&served, &metrics, body, &|| {
                if !signalled.swap(true, Ordering::SeqCst) {
                    let _ = queued_tx.send(());
                }
                false
            })
            .expect("second embeddings ok")
        });
        queued_rx
            .recv_timeout(Duration::from_secs(60))
            .expect("second embeddings queued in channel");

        assert_eq!(metrics.inflight.load(Ordering::Relaxed), 2);
        assert_eq!(metrics.queue_depth(), 0);
        assert_eq!(series(&metrics.prometheus())["poot_queue_depth"], 0.0);

        release_tx.send(()).expect("release first encode");
        first.join().expect("first thread");
        second.join().expect("second thread");
    });

    thread.finish(served);
    assert_eq!(metrics.queue_depth(), 0);
    assert_eq!(metrics.inflight.load(Ordering::Relaxed), 0);
}

/// POOT-1697: generation jobs sent through `lifecycle::submit` while the engine thread is held inside
/// a step sit unread in the `mpsc` channel (before `Scheduler::intake` drains `rx`), and must already
/// count in `poot_queue_depth`.
///
/// Mutation: derive `queue_depth` as `inflight.saturating_sub(batch_size)` (`inflight` is 2 and
/// `batch_size` is 2, reading 0) or publish `Scheduler.waiting.len()` (still 0 before intake); both
/// read 0 instead of 2 and the row goes red.
#[test]
fn jobs_submitted_while_a_step_is_held_are_counted_before_intake() {
    let (first_queued_tx, first_queued_rx) = mpsc::channel();
    let (held_tx, held_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel::<()>();
    let engine = RecordingEngine::new(2).on_step(move |step, rows| {
        // Hold step 1 until `first` has pushed both of its `n = 2` jobs onto `served.engine` (observed
        // via `first`'s `client_gone` poll after its `tx.send` loop). That guarantees `Scheduler::intake`
        // drains the second row before step 2, step 2 runs both rows and publishes `batch_size = 2`, and
        // step 3 holds the engine thread with both rows open regardless of OS thread preemption.
        if step == 1 {
            let _ = first_queued_rx.recv_timeout(Duration::from_secs(60));
        }
        if step == 3 {
            assert_eq!(rows.len(), 2);
            held_tx.send(()).expect("engine held in step 3");
            let _ = release_rx.recv_timeout(Duration::from_secs(60));
        }
        Ok(())
    });
    let metrics = Arc::new(test_metrics("held-step-channel"));
    let (served, thread) = serve_with_fake(engine, tiny_model(), &metrics);
    let first_req: CompletionReq = request_of(r#"{"prompt":"a","max_tokens":4,"n":2}"#);
    let second_req: CompletionReq = request_of(r#"{"prompt":"a","max_tokens":2,"n":2}"#);
    let first_signalled = AtomicBool::new(false);
    let (queued_tx, queued_rx) = mpsc::channel();
    let signalled = AtomicBool::new(false);

    std::thread::scope(|scope| {
        let release_tx = release_tx;
        let first = scope.spawn(|| {
            handle_completion(&served, &metrics, &first_req, &|| {
                if !first_signalled.swap(true, Ordering::SeqCst) {
                    let _ = first_queued_tx.send(());
                }
                false
            })
            .expect("first n=2 ok")
        });
        held_rx
            .recv_timeout(Duration::from_secs(60))
            .expect("step 3 held");
        assert_eq!(metrics.inflight.load(Ordering::Relaxed), 1);
        assert_eq!(metrics.batch_size.load(Ordering::Relaxed), 2);
        assert_eq!(metrics.queue_depth(), 0);

        // `client_gone` is polled in `lifecycle::submit` only after all `n = 2` jobs have been sent
        // on `served.engine`.
        let second = scope.spawn(|| {
            handle_completion(&served, &metrics, &second_req, &|| {
                if !signalled.swap(true, Ordering::SeqCst) {
                    let _ = queued_tx.send(());
                }
                false
            })
            .expect("second n=2 ok")
        });
        queued_rx
            .recv_timeout(Duration::from_secs(60))
            .expect("second request's two jobs sent into mpsc channel");

        assert_eq!(metrics.inflight.load(Ordering::Relaxed), 2);
        assert_eq!(metrics.batch_size.load(Ordering::Relaxed), 2);
        assert_eq!(
            metrics.queue_depth(),
            2,
            "two unread jobs in the mpsc channel while step 3 is held"
        );
        assert_eq!(series(&metrics.prometheus())["poot_queue_depth"], 2.0);

        release_tx.send(()).expect("release step 2");
        first.join().expect("first thread");
        second.join().expect("second thread");
    });

    thread.finish(served);
    assert_eq!(metrics.queue_depth(), 0);
}

/// POOT-1697: every non-admission exit from the generation queue lowers `poot_queue_depth` back to 0
/// at most once and without leaking: client cancellation while waiting, queue-wait expiry
/// (`max_queue_wait`), pre-open validation rejection (`PromptTooLong`), sending on a closed engine
/// channel (`EngineUnavailable`), and an engine fault while jobs wait.
#[test]
fn cancelled_expired_rejected_and_disconnected_jobs_return_queue_depth_to_zero() {
    // 1. Cancelled and queue-expired waiting jobs while the single slot is held, then prompt rejection.
    {
        let (held_tx, held_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel::<()>();
        let engine = RecordingEngine::new(1).on_step(move |step, _| {
            if step == 2 {
                held_tx.send(()).expect("slot held in step 2");
                let _ = release_rx.recv_timeout(Duration::from_secs(60));
            }
            Ok(())
        });
        let metrics = Arc::new(test_metrics("non-happy-queue"));
        let (served, thread) = serve_with_fake(engine, tiny_model(), &metrics);
        let active_req: CompletionReq = request_of(r#"{"prompt":"a","max_tokens":3}"#);
        let (cancel_queued_tx, cancel_queued_rx) = mpsc::channel();
        let cancel_now = AtomicBool::new(false);
        let (overdue_queued_tx, overdue_queued_rx) = mpsc::channel();
        let overdue_signalled = AtomicBool::new(false);

        std::thread::scope(|scope| {
            let release_tx = release_tx;
            let active = scope.spawn(|| {
                handle_completion(&served, &metrics, &active_req, &|| false).expect("active ok")
            });
            held_rx
                .recv_timeout(Duration::from_secs(60))
                .expect("active request holds the slot");
            assert_eq!(metrics.queue_depth(), 0);

            // Queue 2 choices and cancel from `client_gone` once both are in the channel.
            let cancelled = scope.spawn(|| {
                submit(
                    &served.engine,
                    &metrics,
                    TEST_QUEUE_WAIT,
                    vec![
                        generation_request("b", 2, false),
                        generation_request("c", 2, false),
                    ],
                    &|| {
                        let _ = cancel_queued_tx.send(());
                        cancel_now.load(Ordering::SeqCst)
                    },
                    |_, _, _| GenerationControl::Continue(()),
                )
            });
            cancel_queued_rx
                .recv_timeout(Duration::from_secs(60))
                .expect("cancelled request's 2 jobs are in the channel");
            assert_eq!(metrics.queue_depth(), 2);
            cancel_now.store(true, Ordering::SeqCst);
            let cancel_err = cancelled
                .join()
                .expect("cancelled thread")
                .expect_err("client cancelled");
            assert!(matches!(cancel_err, GenerationError::ClientCancelled));

            // Queue 2 more choices with a short `max_queue_wait` that expires while step 2 is still
            // held: `client_gone` runs after `REPLY_POLL_INTERVAL` (100 ms), proving both jobs are in
            // the channel and past their 20 ms `start_by`.
            let overdue = scope.spawn(|| {
                submit(
                    &served.engine,
                    &metrics,
                    Duration::from_millis(20),
                    vec![
                        generation_request("d", 2, false),
                        generation_request("e", 2, false),
                    ],
                    &|| {
                        if !overdue_signalled.swap(true, Ordering::SeqCst) {
                            let _ = overdue_queued_tx.send(());
                        }
                        false
                    },
                    |_, _, _| GenerationControl::Continue(()),
                )
            });
            overdue_queued_rx
                .recv_timeout(Duration::from_secs(60))
                .expect("overdue request's 2 jobs are in the channel and past start_by");
            assert_eq!(
                metrics.queue_depth(),
                4,
                "2 cancelled + 2 overdue jobs remain queued until the held step finishes"
            );

            release_tx.send(()).expect("release step 2");
            let overdue_err = overdue
                .join()
                .expect("overdue thread")
                .expect_err("overdue jobs fail as 503");
            assert_eq!(overdue_err.stream_status(), 503);
            assert_eq!(
                metrics.queue_depth(),
                0,
                "both cancelled and overdue jobs left the queue before overdue failure returned"
            );
            active.join().expect("active thread");
        });

        assert_eq!(metrics.requests_cancelled.load(Ordering::Relaxed), 2);
        assert_eq!(metrics.requests_errored.load(Ordering::Relaxed), 2);
        assert_eq!(metrics.queue_depth(), 0);

        // Pre-open validation rejection (`PromptTooLong`: 65 tokens >= max_seq 64).
        let too_long = "a".repeat(65);
        let rejected = submit(
            &served.engine,
            &metrics,
            TEST_QUEUE_WAIT,
            vec![generation_request(&too_long, 2, false)],
            &|| false,
            |_, _, _| GenerationControl::Continue(()),
        )
        .expect_err("prompt >= max_seq rejected");
        assert_eq!(rejected.stream_status(), 400);
        assert_eq!(metrics.queue_depth(), 0);

        thread.finish(served);
        assert_eq!(metrics.queue_depth(), 0);
    }

    // 2. Closed channel (`EngineUnavailable`): `QueueTicket` drops with the unsent `Job`.
    {
        let metrics = test_metrics("closed-channel");
        let (tx, rx) = mpsc::channel::<EngineMsg>();
        drop(rx);
        let unavailable = submit(
            &tx,
            &metrics,
            TEST_QUEUE_WAIT,
            vec![
                generation_request("a", 2, false),
                generation_request("b", 2, false),
                generation_request("c", 2, false),
            ],
            &|| false,
            |_, _, _| GenerationControl::Continue(()),
        )
        .expect_err("channel disconnected");
        assert!(matches!(unavailable, GenerationError::EngineUnavailable));
        assert_eq!(metrics.queue_depth(), 0);
    }

    // 3. Engine fault while one job holds the slot and two wait.
    {
        let metrics = Arc::new(test_metrics("fault-with-waiting"));
        let engine = RecordingEngine::new(1).on_step(|_, _| Err(faulted("device lost")));
        let (served, thread) = serve_with_fake(engine, tiny_model(), &metrics);
        let fault_err = submit(
            &served.engine,
            &metrics,
            TEST_QUEUE_WAIT,
            vec![
                generation_request("a", 2, false),
                generation_request("b", 2, false),
                generation_request("c", 2, false),
            ],
            &|| false,
            |_, _, _| GenerationControl::Continue(()),
        )
        .expect_err("fault fails active and waiting jobs");
        assert_eq!(fault_err.stream_status(), 500);
        assert_eq!(
            metrics.queue_depth(),
            0,
            "all waiting jobs left the queue before choice 0's fault returned"
        );
        thread.finish(served);
        assert_eq!(metrics.queue_depth(), 0);
    }

    // 4. Deterministic delivery-order check for multi-choice `fail_overdue`: every expired job leaves
    //    `poot_queue_depth` before the first `GenEvent::Failed` is constructed.
    {
        terminal_delivery_probe::reset();
        let mut engine = RecordingEngine::new(1);
        let (exit, metrics, submitted) = serve(
            &mut engine,
            vec![
                JobSpec::new("d", 2).overdue(),
                JobSpec::new("e", 2).overdue(),
            ],
        );
        assert!(matches!(exit, Exit::Shutdown), "{exit:?}");
        assert_eq!(submitted.len(), 2);
        let failures = terminal_delivery_probe::failures();
        assert_eq!(
            failures.iter().map(|s| s.queue_depth).collect::<Vec<_>>(),
            vec![0, 0],
            "fail_overdue lowers queue_depth for every expired sibling before sending choice 0's Failed"
        );
        assert_eq!(metrics.queue_depth(), 0);
    }

    // 5. Deterministic delivery-order check for multi-choice `fail_everything`: unread channel jobs are
    //    drained and all waiting jobs leave `poot_queue_depth` before active or waiting failures fire.
    {
        terminal_delivery_probe::reset();
        let metrics = Arc::new(test_metrics("fault-delivery-order"));
        let (tx, rx) = mpsc::channel();
        for prompt in ["a", "b"] {
            let (mut job, _submitted) = JobSpec::new(prompt, 2).build();
            job.queued = Some(metrics.enter_queue());
            tx.send(EngineMsg::Generate(Box::new(job)))
                .expect("queue pre-fault job");
        }
        let step_metrics = Arc::clone(&metrics);
        let step_tx = tx;
        let mut engine = RecordingEngine::new(1).on_step(move |step, _| {
            if step == 1 {
                // Sent while step 1 runs, so this job sits unread in `rx` when `step` faults.
                let (mut unread, _submitted) = JobSpec::new("c", 2).build();
                unread.queued = Some(step_metrics.enter_queue());
                step_tx
                    .send(EngineMsg::Generate(Box::new(unread)))
                    .expect("queue unread job during faulting step");
            }
            Err(faulted("device lost"))
        });
        let exit = run_engine(&mut engine, &rx, &metrics, &EngineHealth::starting());
        assert!(matches!(exit, Exit::Fault(_)), "{exit:?}");
        let failures = terminal_delivery_probe::failures();
        assert_eq!(
            failures.iter().map(|s| s.queue_depth).collect::<Vec<_>>(),
            vec![0, 0, 0],
            "fail_everything drains rx and lowers queue_depth before sending any Failed event"
        );
        assert_eq!(metrics.queue_depth(), 0);
    }
}

/// POOT-1697: a `"max_tokens": 0` (`max_new == 0`) request enters the generation queue through
/// `lifecycle::submit` with a `QueueTicket`, finishes in `Scheduler::admit` without opening a decode
/// slot, and lowers `poot_queue_depth` to `0` before `GenEvent::deliver_done` publishes the terminal
/// `Done` (and leaves `queue_depth == 0` afterwards, whether the receiver is alive or dropped).
///
/// Mutations:
/// - Omit `job.leave_queue()` at `Scheduler::admit`'s `max_new == 0` branch: `at_delivery.queue_depth`
///   reads `1` instead of `0` and the row goes red deterministically.
/// - Leak the `QueueTicket` (`std::mem::forget(job.queued.take())`): both `at_delivery.queue_depth` and
///   post-completion `metrics.queue_depth()` read `1` and the row goes red.
#[test]
fn max_tokens_zero_lowers_queue_depth_before_delivering_terminal_done() {
    // 1. End-to-end HTTP completion handler (`"max_tokens": 0`) over `run_engine` on this thread.
    {
        terminal_delivery_probe::reset();
        let metrics = Arc::new(test_metrics("max-tokens-zero-http"));
        let (served, rx) = served_over(tiny_model(), 1);
        let req: CompletionReq = request_of(r#"{"prompt":"ab","max_tokens":0}"#);
        let mut engine = RecordingEngine::new(1);

        let body = std::thread::scope(|scope| {
            let worker_metrics = Arc::clone(&metrics);
            let handler = scope.spawn(move || {
                let response = handle_completion(&served, &worker_metrics, &req, &|| false)
                    .expect("max_tokens=0 completion succeeds");
                assert_eq!(
                    worker_metrics.queue_depth(),
                    0,
                    "queue_depth is 0 as soon as handle_completion returns"
                );
                drop(served);
                response
            });
            let exit = run_engine(&mut engine, &rx, &metrics, &EngineHealth::starting());
            assert!(matches!(exit, Exit::Shutdown), "{exit:?}");
            handler.join().expect("completion worker")
        });

        let at_delivery = terminal_delivery_probe::at_delivery()
            .expect("max_new == 0 must deliver its terminal Done through GenEvent::deliver_done");
        assert_eq!(
            at_delivery.queue_depth, 0,
            "queue_depth lowered before terminal Done is delivered"
        );
        assert_eq!(
            (
                at_delivery.completed,
                at_delivery.cancelled,
                at_delivery.errored
            ),
            (1, 0, 0)
        );
        assert_eq!(metrics.queue_depth(), 0);
        assert_eq!(metrics.inflight.load(Ordering::Relaxed), 0);
        assert!(
            engine.events().is_empty(),
            "max_new == 0 never opens a decode slot"
        );
        let parsed: serde_json::Value =
            serde_json::from_str(&body).expect("valid completion response json");
        assert_eq!(parsed["choices"][0]["finish_reason"], "length");
        assert_eq!(parsed["choices"][0]["text"], "");
        assert_eq!(parsed["usage"]["completion_tokens"], 0);
    }

    // 2. Dropped reply receiver on a `max_new == 0` job holding a `QueueTicket`.
    {
        terminal_delivery_probe::reset();
        let metrics = test_metrics("max-tokens-zero-cancelled");
        let mut engine = RecordingEngine::new(1);
        let (mut job, submitted) = JobSpec::new("ab", 0).build();
        drop(submitted.replies);
        job.queued = Some(metrics.enter_queue());
        assert_eq!(metrics.queue_depth(), 1);
        let (tx, rx) = mpsc::channel();
        tx.send(EngineMsg::Generate(Box::new(job)))
            .expect("queue max_new=0 job");
        drop(tx);
        let exit = run_engine(&mut engine, &rx, &metrics, &EngineHealth::starting());
        assert!(matches!(exit, Exit::Shutdown), "{exit:?}");
        let at_delivery = terminal_delivery_probe::at_delivery()
            .expect("undelivered max_new == 0 still goes through deliver_terminal");
        assert_eq!(at_delivery.queue_depth, 0);
        assert_eq!(
            (
                at_delivery.completed,
                at_delivery.cancelled,
                at_delivery.errored
            ),
            (0, 1, 0)
        );
        assert_eq!(metrics.queue_depth(), 0);
    }
}
