//! The writers of the series that truly read zero after one served request (POOT-1259 SC-001):
//! each is driven off zero by the production loop over the recording fake.

use std::collections::BTreeSet;

use poot_llm::driver::speculate::NotSpeculated;

use super::exposition::{ZERO_AFTER_ONE_REQUEST, series};
use super::*;
use crate::handlers::handle_completion;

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
