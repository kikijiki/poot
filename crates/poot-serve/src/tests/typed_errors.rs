//! POOT-1250: a failure crosses the engine boundary as the value that caused it. The HTTP status is read
//! from that value, and a failure the loop cannot hide (a token with no text) fails its request.

use poot_llm::driver::error::{DriverError, InvalidRequest, PreparedSetRefusal};

use super::*;
use crate::types::AccountedGenerationFailure;

/// SC-002: a driver capacity refusal is answered by what the driver's error is, through the engine
/// failure and the generation error to the response. The three refusals say different things, so a status
/// read from the message, or from the type of an error that was flattened to its message, is wrong for
/// them. Mutation: erase the cause to its message and downcast for the status, defaulting to 500
/// (`ApiError::status_and_type`); the first refusal reads `(500, "server_error")` and the row goes red.
#[test]
fn a_driver_capacity_refusal_is_answered_from_its_typed_cause() {
    let metrics = test_metrics("capacity");
    let refusals: [(DriverError, (u16, &str)); 3] = [
        (
            InvalidRequest::Capacity {
                prompt: 60,
                max_new: 10,
                max: 64,
            }
            .into(),
            (400, "invalid_request_error"),
        ),
        (
            InvalidRequest::NoRoom { needed_blocks: 3 }.into(),
            (400, "invalid_request_error"),
        ),
        (
            PreparedSetRefusal::Bytes {
                charge: 1,
                held: 2,
                would_retain: 3,
                limit: 2,
            }
            .into(),
            (503, "server_error"),
        ),
    ];
    for (refusal, expected) in refusals {
        let cause = Failure::refused(refusal.into());
        let failure = AccountedGenerationFailure::new(&metrics, cause);
        let error = ApiError::from(GenerationError::EngineFailed(failure));
        assert_eq!(error.status_and_type(), expected, "{error}");
    }
}

/// A token the detokenizer cannot turn into text fails its request, streamed or not: the answer would
/// otherwise silently lack it. The request beside it completes and the engine serves on. Mutation: take an
/// empty piece for a failed one (`unwrap_or_default` on `piece` and `decode` in `commit_tokens` and
/// `flush_text`); the request completes and the row goes red.
///
/// The rendered error (what the response body and the log print) keeps the cause once: `GenerationError`
/// forwards `source()` to the accounted failure, so `error_chain` reaches the detokenizer. Mutation: make
/// `EngineFailed` a plain `{0}` field with no `#[source]`; the rendered text loses `token 5` and this row
/// goes red.
#[test]
fn a_token_that_cannot_be_detokenized_fails_its_request_alone() {
    for streamed in [false, true] {
        // The first sequence picks token 5 second; the other picks only 7.
        let mut engine = RecordingEngine::new(2)
            .picking(|seq, committed| vec![if seq == 1 && committed == 1 { 5 } else { 7 }]);
        engine.undetokenizable = Some(5);
        let spec = |prompt| {
            let spec = JobSpec::new(prompt, 3);
            if streamed { spec.streaming() } else { spec }
        };
        let (exit, metrics, submitted) = serve(&mut engine, vec![spec("ab"), spec("cd")]);
        assert!(matches!(exit, Exit::Shutdown), "{exit:?}");
        let failed: Vec<bool> = submitted
            .iter()
            .map(|request| match outcome(request).1 {
                GenEvent::Failed(failure) => {
                    assert_eq!(
                        failure.class(),
                        poot_llm::driver::error::FailureClass::Step,
                        "{failure}"
                    );
                    // Render what the response and the log print, not the inner failure.
                    let error = GenerationError::EngineFailed(failure);
                    let rendered = poot_runtime_common::error_chain(&error);
                    assert!(rendered.contains("token 5"), "{rendered}");
                    assert_eq!(
                        rendered.matches("token 5").count(),
                        1,
                        "the cause is printed once: {rendered}"
                    );
                    let body = crate::http::error_body(500, &rendered, "server_error");
                    assert!(body.contains("token 5"), "{body}");
                    true
                }
                GenEvent::Done(completion) => {
                    assert_eq!(completion.text, "<7><7><7>", "streamed {streamed}");
                    false
                }
                GenEvent::Token(..) => panic!("outcome returns the terminal"),
            })
            .collect();
        assert_eq!(
            failed.iter().filter(|&&failed| failed).count(),
            1,
            "streamed {streamed}: exactly the request with the token fails"
        );
        assert_eq!(metrics.requests_errored.load(Ordering::Relaxed), 1);
    }
}
