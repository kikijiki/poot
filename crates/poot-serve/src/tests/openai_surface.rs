//! The OpenAI surface (POOT-1257): what a request body may hold, what identifies a reply, the text a reply
//! carries streamed and not, and when a stream reports usage. Every row drives the production
//! `http::handle` over a loopback socket with the recording fake running the production loop.

use std::time::{SystemTime, UNIX_EPOCH};

use super::lifecycle::{json_body, roundtrip, sse_frames, status_line};
use super::*;
use crate::api::default_max;

const COMPLETIONS: &str = "/v1/completions";
const CHAT: &str = "/v1/chat/completions";

/// A model whose token `n` is picked after `n - 1` committed tokens: it never samples the fake's
/// end-of-sequence token before token 99.
fn counting() -> RecordingEngine {
    let mut engine = RecordingEngine::new(1).picking(|_, committed| vec![committed as u32 + 1]);
    engine.widest = 256;
    engine.max_seq = 4096;
    engine
}

/// `engine` serves `bodies`, one request after another: each response, and the engine's events.
fn exchange_with(
    engine: RecordingEngine,
    model: Arc<ModelHandle>,
    requests: &[(&str, serde_json::Value)],
) -> (Vec<String>, Vec<Event>) {
    let metrics = Arc::new(test_metrics("surface-model"));
    let (served, thread) = serve_with_fake(engine, model, &metrics);
    let responses = requests
        .iter()
        .map(|(path, body)| roundtrip(&served, &metrics, "POST", path, &body.to_string()))
        .collect();
    let events = thread.finish(served).events();
    (responses, events)
}

fn exchange(requests: &[(&str, serde_json::Value)]) -> (Vec<String>, Vec<Event>) {
    exchange_with(counting(), tiny_model(), requests)
}

/// The JSON body of a 200.
fn ok_body(response: &str) -> serde_json::Value {
    assert_eq!(status_line(response), "HTTP/1.1 200 OK", "{response}");
    json_body(response)
}

fn with(mut body: serde_json::Value, extra: serde_json::Value) -> serde_json::Value {
    body.as_object_mut()
        .expect("a request is an object")
        .extend(extra.as_object().expect("fields are an object").clone());
    body
}

fn completion() -> serde_json::Value {
    serde_json::json!({ "prompt": "a" })
}

fn chat() -> serde_json::Value {
    serde_json::json!({ "messages": [{ "role": "user", "content": "a" }] })
}

/// Every optional field of `route`, set to `null`.
fn all_null(fields: &[&str]) -> serde_json::Value {
    serde_json::Value::Object(
        fields
            .iter()
            .map(|field| (field.to_string(), serde_json::Value::Null))
            .collect(),
    )
}

const SHARED_FIELDS: [&str; 22] = [
    "model",
    "user",
    "temperature",
    "top_k",
    "top_p",
    "seed",
    "min_p",
    "repetition_penalty",
    "presence_penalty",
    "frequency_penalty",
    "logit_bias",
    "max_tokens",
    "stream",
    "stream_options",
    "stop",
    "ignore_eos",
    "logprobs",
    "guided_choice",
    "guided_regex",
    "guided_grammar",
    "guided_json",
    "response_format",
];

const COMPLETION_ONLY_FIELDS: [&str; 2] = ["n", "lora_adapter"];
const CHAT_ONLY_FIELDS: [&str; 6] = [
    "n",
    "lora_adapter",
    "max_completion_tokens",
    "top_logprobs",
    "tools",
    "tool_choice",
];

/// POOT-1257 SC-001: a `null` field is an absent one. Every optional field of both generation routes set
/// to `null`, and a `null` field no route has, are served like the request without them: the same text,
/// at the default token cap. Mutation: keep the `null` fields in `api::parse_request` (drop the
/// `retain`); `"temperature": null` is a 400 again.
#[test]
fn a_null_field_is_an_absent_field() {
    for (path, plain, only, reply) in [
        (
            COMPLETIONS,
            completion(),
            &COMPLETION_ONLY_FIELDS[..],
            "/choices/0/text",
        ),
        (
            CHAT,
            chat(),
            &CHAT_ONLY_FIELDS[..],
            "/choices/0/message/content",
        ),
    ] {
        let temperature = with(plain.clone(), serde_json::json!({ "temperature": null }));
        let every = with(
            with(plain.clone(), all_null(&SHARED_FIELDS)),
            with(all_null(only), serde_json::json!({ "suffix": null })),
        );
        let (responses, events) =
            exchange(&[(path, plain.clone()), (path, temperature), (path, every)]);
        let replies: Vec<serde_json::Value> = responses.iter().map(|r| ok_body(r)).collect();
        for body in &replies[1..] {
            assert_eq!(body.pointer(reply), replies[0].pointer(reply), "{path}");
            assert_eq!(body["usage"], replies[0]["usage"], "{path}");
        }
        let caps: Vec<usize> = events
            .iter()
            .filter_map(|event| match event {
                Event::Open { max_new, .. } => Some(*max_new),
                _ => None,
            })
            .collect();
        assert_eq!(caps, [default_max(); 3], "{path}: {events:?}");
    }
    // A required field set to `null` is a missing one.
    let (responses, events) = exchange(&[(COMPLETIONS, serde_json::json!({ "prompt": null }))]);
    assert_eq!(status_line(&responses[0]), "HTTP/1.1 400 Bad Request");
    assert!(
        responses[0].contains("missing field `prompt`"),
        "{}",
        responses[0]
    );
    assert!(events.is_empty(), "{events:?}");
}

/// Each raw body must be a 400 `invalid_request_error` whose message holds every one of its needles, and
/// none may reach the engine.
fn assert_refused(cases: &[(&str, String, &[&str])]) {
    for (path, body, needles) in cases {
        let metrics = Arc::new(test_metrics("surface-model"));
        let (served, thread) = serve_with_fake(counting(), tiny_model(), &metrics);
        let response = roundtrip(&served, &metrics, "POST", path, body);
        let events = thread.finish(served).events();
        let shown: String = body.chars().take(200).collect();
        assert_eq!(
            status_line(&response),
            "HTTP/1.1 400 Bad Request",
            "{path} {shown}: {response}"
        );
        let error = json_body(&response);
        assert_eq!(error["error"]["type"], "invalid_request_error", "{error}");
        let message = error["error"]["message"].as_str().expect("a message");
        for needle in *needles {
            assert!(
                message.contains(needle),
                "{path} {shown}: {needle:?} is not in {message:?}"
            );
        }
        assert!(events.is_empty(), "{path} {shown}: {events:?}");
    }
}

/// POOT-1257 F3: an object that names a key twice is refused, at every depth: keeping one of the two
/// values would answer a different request than the one sent, and a proxy that kept the other would have
/// checked a different one. Mutation: let the later value win in `UniqueKeysVisitor::visit_map` (insert
/// into the map without looking); the bodies are served.
#[test]
fn a_duplicate_key_is_refused_at_every_depth() {
    let message = r#""messages":[{"role":"user","content":"a"}]"#;
    assert_refused(&[
        (
            COMPLETIONS,
            r#"{"prompt":"a","max_tokens":1,"max_tokens":100}"#.to_string(),
            &["duplicate key `max_tokens`"],
        ),
        (
            COMPLETIONS,
            r#"{"prompt":"a","max_tokens":1,"max_tokens":null}"#.to_string(),
            &["duplicate key `max_tokens`"],
        ),
        (
            COMPLETIONS,
            r#"{"prompt":"a","temperature":0,"temperature":2}"#.to_string(),
            &["duplicate key `temperature`"],
        ),
        (
            COMPLETIONS,
            r#"{"prompt":"a","logit_bias":{"5":1,"5":-1}}"#.to_string(),
            &["duplicate key `5`"],
        ),
        (
            CHAT,
            r#"{"messages":[{"role":"system","role":"user","content":"a"}]}"#.to_string(),
            &["duplicate key `role`"],
        ),
        (
            CHAT,
            format!(
                r#"{{{message},"stream":true,"stream_options":{{"include_usage":true,"include_usage":false}}}}"#
            ),
            &["duplicate key `include_usage`"],
        ),
        (
            CHAT,
            format!(
                r#"{{{message},"tools":[{{"type":"function","function":{{"name":"a","name":"b"}}}}]}}"#
            ),
            &["duplicate key `name`"],
        ),
        (
            "/v1/embeddings",
            r#"{"input":"a","input":"b"}"#.to_string(),
            &["duplicate key `input`"],
        ),
        (
            "/v1/rerank",
            r#"{"query":"a","query":"b","documents":["c"]}"#.to_string(),
            &["duplicate key `query`"],
        ),
    ]);
}

/// POOT-1257 F4: a value of the wrong type is refused naming its field, nested ones by their path.
/// Mutation: answer the serde error alone from `Fields::wrong` (drop the name); no message names a
/// field.
#[test]
fn a_wrong_type_names_its_field() {
    let completion = |field: &str| format!(r#"{{"prompt":"a",{field}}}"#);
    let chat = |field: &str| format!(r#"{{"messages":[{{"role":"user","content":"a"}}],{field}}}"#);
    assert_refused(&[
        (
            COMPLETIONS,
            completion(r#""temperature":"hot""#),
            &["`temperature`: ", "expected f32"],
        ),
        (
            COMPLETIONS,
            completion(r#""max_tokens":-1"#),
            &["`max_tokens`: ", "expected usize"],
        ),
        (COMPLETIONS, completion(r#""top_p":{}"#), &["`top_p`: "]),
        (COMPLETIONS, completion(r#""stop":5"#), &["`stop`: "]),
        (
            COMPLETIONS,
            completion(r#""logit_bias":{"1":"x"}"#),
            &["`logit_bias`: "],
        ),
        (
            COMPLETIONS,
            completion(r#""guided_choice":"a""#),
            &["`guided_choice`: "],
        ),
        (COMPLETIONS, completion(r#""model":5"#), &["`model`: "]),
        (
            COMPLETIONS,
            r#"{"prompt":["a"]}"#.to_string(),
            &["`prompt`: "],
        ),
        (CHAT, chat(r#""stream":"yes""#), &["`stream`: "]),
        (
            CHAT,
            chat(r#""stream":true,"stream_options":{"include_usage":"yes"}"#),
            &["`stream_options.include_usage`: "],
        ),
        (
            CHAT,
            chat(r#""stream_options":5"#),
            &["`stream_options` is not a JSON object"],
        ),
        (CHAT, r#"{"messages":"hi"}"#.to_string(), &["`messages`: "]),
        (
            CHAT,
            r#"{"messages":[{"role":"user","content":"a"},{"role":5}]}"#.to_string(),
            &["`messages[1].role`: "],
        ),
        (
            CHAT,
            r#"{"messages":[{"content":"a"}]}"#.to_string(),
            &["missing field `messages[0].role`"],
        ),
        (
            CHAT,
            r#"{"messages":[{"role":"user","content":5}]}"#.to_string(),
            &["`messages[0].content`: ", "must be a string"],
        ),
        (
            CHAT,
            r#"{"messages":[7]}"#.to_string(),
            &["`messages[0]` is not a JSON object"],
        ),
        (
            "/v1/embeddings",
            r#"{"input":5}"#.to_string(),
            &["`input`: "],
        ),
        (
            "/v1/rerank",
            r#"{"query":"a","documents":["b"],"top_n":"3"}"#.to_string(),
            &["`top_n`: "],
        ),
        (
            COMPLETIONS,
            "[1]".to_string(),
            &["the request body is not a JSON object"],
        ),
    ]);
}

/// POOT-1257 F5: what a refusal repeats of a request is bounded, however much the request holds: a
/// few field names and a count, each name and each quoted value cut short. Mutations: name every
/// unsupported field in `Fields::finish`; or do not clip in `Fields::wrong`.
#[test]
fn an_error_repeats_only_a_bounded_part_of_the_request() {
    let long = "k".repeat(1 << 20);
    let many: String = (0..20_000).map(|i| format!(r#","f{i:05}":1"#)).collect();
    for (body, needle) in [
        (format!(r#"{{"prompt":"a"{many}}}"#), "and 19992 more"),
        (format!(r#"{{"prompt":"a","{long}":1}}"#), "kkk..."),
        (
            format!(r#"{{"prompt":"a","temperature":"{long}"}}"#),
            "`temperature`: ",
        ),
        (
            format!(r#"{{"prompt":"a","{long}":1,"{long}":2}}"#),
            "duplicate key `kkk",
        ),
    ] {
        let (responses, events) = {
            let metrics = Arc::new(test_metrics("surface-model"));
            let (served, thread) = serve_with_fake(counting(), tiny_model(), &metrics);
            let response = roundtrip(&served, &metrics, "POST", COMPLETIONS, &body);
            (response, thread.finish(served).events())
        };
        assert_eq!(status_line(&responses), "HTTP/1.1 400 Bad Request");
        let message = json_body(&responses)["error"]["message"]
            .as_str()
            .expect("a message")
            .to_string();
        assert!(message.contains(needle), "{needle:?}: {}", message.len());
        assert!(message.len() < 1024, "{needle:?}: {} bytes", message.len());
        assert!(events.is_empty(), "{events:?}");
    }
}

/// A field the server does not act on is accepted with the one value that asks for what it already
/// does, and any other value is a 400 naming the field and that value. The rows after this one hold the
/// server to what each accepted value says. Mutation: accept every value in `Fields::only`; the refused
/// bodies are served.
#[test]
fn a_value_that_asks_for_what_the_server_does_is_the_only_one_accepted() {
    let chat_with = |extra: serde_json::Value| (CHAT, with(chat(), extra));
    let completion_with = |extra: serde_json::Value| (COMPLETIONS, with(completion(), extra));
    let streamed =
        |extra: serde_json::Value| serde_json::json!({ "stream": true, "stream_options": extra });
    let rerank = |extra: serde_json::Value| {
        (
            "/v1/rerank",
            with(
                serde_json::json!({ "query": "a", "documents": ["b"] }),
                extra,
            ),
        )
    };
    let accepted = [
        chat_with(serde_json::json!({ "parallel_tool_calls": true })),
        chat_with(serde_json::json!({ "store": false })),
        chat_with(streamed(
            serde_json::json!({ "include_obfuscation": false }),
        )),
        completion_with(serde_json::json!({ "echo": false })),
        completion_with(serde_json::json!({ "best_of": 1 })),
        completion_with(streamed(
            serde_json::json!({ "include_obfuscation": false }),
        )),
    ];
    for request in accepted {
        let (responses, _) = exchange(std::slice::from_ref(&request));
        assert_eq!(
            status_line(&responses[0]),
            "HTTP/1.1 200 OK",
            "{}: {}",
            request.1,
            responses[0]
        );
    }
    let refused = [
        (
            chat_with(serde_json::json!({ "parallel_tool_calls": false })),
            "parallel_tool_calls",
            "`true`",
        ),
        (
            chat_with(serde_json::json!({ "parallel_tool_calls": "true" })),
            "parallel_tool_calls",
            "`true`",
        ),
        (
            chat_with(serde_json::json!({ "store": true })),
            "store",
            "`false`",
        ),
        (
            chat_with(streamed(serde_json::json!({ "include_obfuscation": true }))),
            "stream_options.include_obfuscation",
            "`false`",
        ),
        (
            completion_with(serde_json::json!({ "echo": true })),
            "echo",
            "`false`",
        ),
        (
            completion_with(serde_json::json!({ "best_of": 2 })),
            "best_of",
            "`1`",
        ),
        (
            completion_with(serde_json::json!({ "best_of": 1, "n": 3 })),
            "best_of",
            "`3`",
        ),
        (
            rerank(serde_json::json!({ "return_documents": true })),
            "return_documents",
            "`false`",
        ),
    ];
    for ((path, body), field, value) in refused {
        let named = format!("`{field}`");
        assert_refused(&[(path, body.to_string(), &[named.as_str(), value])]);
    }
    // A value is accepted only on the route where it means that.
    for ((path, body), field) in [
        (
            completion_with(serde_json::json!({ "parallel_tool_calls": true })),
            "parallel_tool_calls",
        ),
        (
            completion_with(serde_json::json!({ "store": false })),
            "store",
        ),
        (chat_with(serde_json::json!({ "echo": false })), "echo"),
        (chat_with(serde_json::json!({ "best_of": 1 })), "best_of"),
    ] {
        let named = format!("unsupported request field(s): `{field}`");
        assert_refused(&[(path, body.to_string(), &[named.as_str()])]);
    }
}

/// A SentencePiece codec whose tokens 3 and 4 are whole Hermes tool calls of `first` and `second`.
fn two_calls_codec() -> poot_text::TextCodec {
    let call = |name: &str| {
        format!("<tool_call>\n{{\"name\": \"{name}\", \"arguments\": {{}}}}\n</tool_call>")
    };
    let tokens = vec![
        "<unk>".to_string(),
        "<s>".to_string(),
        "</s>".to_string(),
        call("first"),
        call("second"),
    ];
    poot_text::TextCodec::from_gguf(
        &poot_text::GgufVocab {
            model: Some("llama".into()),
            scores: Some(vec![0.0; tokens.len()]),
            tokens: Some(tokens),
            unknown_token_id: Some(0),
            ..poot_text::GgufVocab::default()
        },
        2,
        poot_text::ChatFormat::ChatML,
    )
    .expect("build the SPM codec")
}

/// `parallel_tool_calls: true` is what the server does: it limits no reply to one call, and every call
/// the model's reply holds comes back, streamed and not. Mutation: keep the first parsed call in
/// `parse_tool_calls` (`.take(1)`).
#[test]
fn every_tool_call_of_a_reply_is_returned() {
    let mut engine = counting().picking(|_, committed| vec![3 + committed as u32]);
    engine.codec = Some(two_calls_codec());
    let tools = serde_json::json!([
        { "type": "function", "function": { "name": "first" } },
        { "type": "function", "function": { "name": "second" } },
    ]);
    let body = with(
        chat(),
        serde_json::json!({ "max_tokens": 2, "tools": tools, "parallel_tool_calls": true }),
    );
    let streamed = with(body.clone(), serde_json::json!({ "stream": true }));
    let (responses, _) = exchange_with(engine, tiny_model(), &[(CHAT, body), (CHAT, streamed)]);
    let names = |calls: &serde_json::Value| -> Vec<String> {
        calls
            .as_array()
            .unwrap_or_else(|| panic!("no tool calls: {calls}"))
            .iter()
            .map(|call| call["function"]["name"].as_str().unwrap().to_string())
            .collect()
    };
    let whole = ok_body(&responses[0]);
    assert_eq!(
        names(&whole["choices"][0]["message"]["tool_calls"]),
        ["first", "second"]
    );
    let deltas = sse_frames(&responses[1])
        .iter()
        .find_map(|frame| frame.pointer("/choices/0/delta/tool_calls").cloned())
        .expect("a tool-call delta");
    assert_eq!(names(&deltas), ["first", "second"]);
}

/// The other accepted values are what the server does too. `store: false`: it keeps no completion, so
/// none can be read back. `echo: false`: a completion's text is the generated text, without the prompt.
/// `best_of: n`: it generates `n` candidates and returns them all. `include_obfuscation: false`: a
/// chunk carries nothing but its documented fields. `return_documents: false`: a rerank result is an
/// index and a score.
#[test]
fn the_server_does_what_each_accepted_value_asks_for() {
    let metrics = Arc::new(test_metrics("surface-model"));
    let mut engine = RecordingEngine::new(2).picking(|_, committed| vec![committed as u32 + 1]);
    engine.widest = 256;
    engine.max_seq = 4096;
    let (served, thread) = serve_with_fake(engine, tiny_model(), &metrics);
    let post = |path: &str, body: serde_json::Value| {
        roundtrip(&served, &metrics, "POST", path, &body.to_string())
    };

    let stored = ok_body(&post(
        CHAT,
        with(
            chat(),
            serde_json::json!({ "max_tokens": 1, "store": false }),
        ),
    ));
    let id = stored["id"].as_str().expect("an id");
    for path in [format!("{CHAT}/{id}"), CHAT.to_string()] {
        let read_back = roundtrip(&served, &metrics, "GET", &path, "");
        assert!(
            !read_back.starts_with("HTTP/1.1 200"),
            "a completion can be read back: {read_back}"
        );
    }

    let echoed = ok_body(&post(
        COMPLETIONS,
        serde_json::json!({ "prompt": "abc", "max_tokens": 2, "n": 2, "best_of": 2, "echo": false }),
    ));
    let choices = echoed["choices"].as_array().expect("choices");
    assert_eq!(choices.len(), 2, "{echoed}");
    for choice in choices {
        assert_eq!(
            choice["text"], "<1><2>",
            "the generated text alone: {echoed}"
        );
    }

    let streamed = post(
        COMPLETIONS,
        serde_json::json!({
            "prompt": "a", "max_tokens": 2, "stream": true,
            "stream_options": { "include_usage": true, "include_obfuscation": false },
        }),
    );
    for frame in sse_frames(&streamed) {
        for key in frame.as_object().expect("a chunk").keys() {
            assert!(
                [
                    "id", "object", "created", "model", "choices", "usage", "timing"
                ]
                .contains(&key.as_str()),
                "{frame}"
            );
        }
        for choice in frame["choices"].as_array().expect("choices") {
            for key in choice.as_object().expect("a choice").keys() {
                assert!(
                    ["index", "text", "finish_reason"].contains(&key.as_str()),
                    "{frame}"
                );
            }
        }
    }
    let events = thread.finish(served).events();
    let opens = events
        .iter()
        .filter(|event| matches!(event, Event::Open { .. }))
        .count();
    assert_eq!(opens, 4, "one job each, and two for n = 2: {events:?}");

    // A rerank encodes the query and each document: three rows.
    let metrics = Arc::new(test_metrics("surface-model"));
    let (served, thread) = serve_with_fake(RecordingEngine::new(3), tiny_model(), &metrics);
    let ranked = ok_body(&roundtrip(
        &served,
        &metrics,
        "POST",
        "/v1/rerank",
        &serde_json::json!({ "query": "a", "documents": ["b", "c"], "return_documents": false })
            .to_string(),
    ));
    thread.finish(served);
    for result in ranked["results"].as_array().expect("results") {
        let keys: Vec<&String> = result.as_object().expect("a result").keys().collect();
        assert_eq!(keys, ["index", "relevance_score"], "{ranked}");
    }
}

/// A field the route does not have is a typed 400 naming it, and nothing reaches the engine: dropping it
/// would answer a different request than the one sent. Mutation: return `Ok(())` from `Fields::finish`
/// whatever is left; every request is served (200) and the row goes red.
#[test]
fn an_unsupported_field_is_a_typed_400_naming_it() {
    let cases = [
        (COMPLETIONS, completion(), "suffix", serde_json::json!("x")),
        (COMPLETIONS, completion(), "tools", serde_json::json!([])),
        (CHAT, chat(), "reasoning_effort", serde_json::json!("high")),
        (CHAT, chat(), "temprature", serde_json::json!(0.5)),
        (
            CHAT,
            with(chat(), serde_json::json!({ "stream": true })),
            "stream_options.continuous_usage_stats",
            serde_json::json!({ "include_usage": true, "continuous_usage_stats": true }),
        ),
        (
            "/v1/embeddings",
            serde_json::json!({ "input": "a" }),
            "dimensions",
            serde_json::json!(8),
        ),
        (
            "/v1/rerank",
            serde_json::json!({ "query": "a", "documents": ["b"] }),
            "max_chunks_per_doc",
            serde_json::json!(1),
        ),
    ];
    for (path, body, field, value) in cases {
        // A nested field is sent inside the object it is named in.
        let key = field.split('.').next().expect("a name");
        let mut body = body;
        body[key] = value;
        let (responses, events) = exchange(&[(path, body)]);
        assert_eq!(
            status_line(&responses[0]),
            "HTTP/1.1 400 Bad Request",
            "{path} {field}: {}",
            responses[0]
        );
        let error = json_body(&responses[0]);
        assert_eq!(error["error"]["type"], "invalid_request_error", "{error}");
        let message = error["error"]["message"].as_str().expect("a message");
        assert!(message.contains(&format!("`{field}`")), "{path}: {message}");
        assert!(events.is_empty(), "{path} {field}: {events:?}");
    }
    // `model` and `user` are the two fields every client may send that change no reply.
    let labelled = serde_json::json!({ "model": "any-name", "user": "u-1" });
    let (responses, _) = exchange(&[
        (COMPLETIONS, with(completion(), labelled.clone())),
        (CHAT, with(chat(), labelled)),
    ]);
    for response in &responses {
        ok_body(response);
    }
}

fn unix_seconds() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("after 1970")
        .as_secs()
}

/// Every reply carries its own `id` and its creation time, and every chunk of a stream carries the same
/// `id`, `created` and `model`, the usage chunk included. Mutation: return a constant id from
/// `ReplyId::new`; two requests share it and the row goes red.
#[test]
fn every_reply_has_its_own_id_and_creation_time_on_every_chunk() {
    for (path, body, prefix, object, chunk_object) in [
        (
            COMPLETIONS,
            completion(),
            "cmpl-",
            "text_completion",
            "text_completion",
        ),
        (
            CHAT,
            chat(),
            "chatcmpl-",
            "chat.completion",
            "chat.completion.chunk",
        ),
    ] {
        let body = with(body, serde_json::json!({ "max_tokens": 2 }));
        let streamed = with(
            body.clone(),
            serde_json::json!({ "stream": true, "stream_options": { "include_usage": true } }),
        );
        let before = unix_seconds();
        let (responses, _) = exchange(&[
            (path, body.clone()),
            (path, body),
            (path, streamed.clone()),
            (path, streamed),
        ]);
        let after = unix_seconds();
        let mut ids = Vec::new();
        let check = |reply: &serde_json::Value, object: &str| -> String {
            let id = reply["id"]
                .as_str()
                .unwrap_or_else(|| panic!("no id: {reply}"));
            assert!(id.starts_with(prefix) && id.len() > prefix.len(), "{reply}");
            let created = reply["created"]
                .as_u64()
                .unwrap_or_else(|| panic!("no created: {reply}"));
            assert!((before..=after).contains(&created), "{reply}");
            assert_eq!(reply["model"], "surface-model", "{reply}");
            assert_eq!(reply["object"], object, "{reply}");
            id.to_string()
        };
        for response in &responses[..2] {
            ids.push(check(&ok_body(response), object));
        }
        for response in &responses[2..] {
            let frames = sse_frames(response);
            assert!(frames.len() > 2, "{response}");
            let first = check(&frames[0], chunk_object);
            for frame in &frames {
                assert_eq!(check(frame, chunk_object), first, "{response}");
                assert_eq!(frame["created"], frames[0]["created"], "{response}");
            }
            ids.push(first);
        }
        let mut distinct = ids.clone();
        distinct.sort();
        distinct.dedup();
        assert_eq!(distinct.len(), ids.len(), "{path}: {ids:?}");
    }
}

/// A stream ends with a usage chunk only for `stream_options.include_usage: true`, as OpenAI's does.
/// Mutation: emit the chunk unless `include_usage` is `Some(false)`; the first three bodies get one.
#[test]
fn a_stream_reports_usage_only_when_asked() {
    for (path, body) in [(COMPLETIONS, completion()), (CHAT, chat())] {
        let body = with(body, serde_json::json!({ "max_tokens": 2, "stream": true }));
        let options = |options: serde_json::Value| {
            with(
                body.clone(),
                serde_json::json!({ "stream_options": options }),
            )
        };
        let (responses, _) = exchange(&[
            (path, body.clone()),
            (path, options(serde_json::json!({}))),
            (path, options(serde_json::json!({ "include_usage": false }))),
            (path, options(serde_json::json!({ "include_usage": true }))),
        ]);
        let usage_chunks: Vec<usize> = responses
            .iter()
            .map(|response| {
                assert!(response.ends_with("data: [DONE]\n\n"), "{response}");
                sse_frames(response)
                    .iter()
                    .filter(|frame| frame.get("usage").is_some())
                    .count()
            })
            .collect();
        assert_eq!(usage_chunks, [0, 0, 0, 1], "{path}");
    }
}

/// A SentencePiece codec whose tokens 3 to 5 are a word-initial `ok`, a lone space and a newline.
fn spaced_codec() -> poot_text::TextCodec {
    let tokens: Vec<String> = ["<unk>", "<s>", "</s>", "\u{2581}ok", "\u{2581}", "\n"]
        .map(String::from)
        .to_vec();
    poot_text::TextCodec::from_gguf(
        &poot_text::GgufVocab {
            model: Some("llama".into()),
            scores: Some(vec![0.0; tokens.len()]),
            tokens: Some(tokens),
            unknown_token_id: Some(0),
            ..poot_text::GgufVocab::default()
        },
        2,
        poot_text::ChatFormat::ChatML,
    )
    .expect("build the SPM codec")
}

/// The text of a streamed reply: its content deltas joined.
fn streamed_text(response: &str, delta: &str) -> String {
    sse_frames(response)
        .iter()
        .filter_map(|frame| frame.pointer(delta)?.as_str())
        .collect()
}

/// POOT-1257 SC-004: a reply that ends in whitespace is byte-identical streamed and not, on both routes,
/// the leading space of a word-initial SentencePiece token included. The model says `" ok"`, then a
/// space or a newline, so the reply starts and ends in whitespace.
/// Mutations: trim the non-streaming chat content (`completion.text.trim_end()` in `handle_chat`); or
/// decode an untracked reply's generated tokens alone (`self.decode(&tokens[gen_start..])` as the body of
/// `TextCodec::generated_text`), which loses the leading space.
#[test]
fn a_reply_is_byte_identical_streamed_and_not() {
    for last in [4u32, 5] {
        let want = if last == 4 { " ok " } else { " ok\n" };
        for (path, body, whole, delta) in [
            (
                COMPLETIONS,
                completion(),
                "/choices/0/text",
                "/choices/0/text",
            ),
            (
                CHAT,
                chat(),
                "/choices/0/message/content",
                "/choices/0/delta/content",
            ),
        ] {
            let mut engine =
                counting().picking(move |_, committed| vec![if committed == 0 { 3 } else { last }]);
            engine.codec = Some(spaced_codec());
            let body = with(body, serde_json::json!({ "max_tokens": 2 }));
            let streamed = with(body.clone(), serde_json::json!({ "stream": true }));
            let (responses, _) =
                exchange_with(engine, tiny_model(), &[(path, body), (path, streamed)]);
            let reply = ok_body(&responses[0]);
            assert_eq!(
                reply.pointer(whole).and_then(|text| text.as_str()),
                Some(want),
                "{path}: {reply}"
            );
            assert_eq!(streamed_text(&responses[1], delta), want, "{path}");
        }
    }
}

/// `/v1/completions` reports logprobs in OpenAI's legacy completions shape: parallel `tokens`,
/// `token_logprobs`, `top_logprobs` (a map per token) and `text_offset`, the characters of the tokens
/// before each one. Chat keeps its `content` array. Mutation: report the completion's logprobs with the
/// chat shape; there is no `tokens` array.
#[test]
fn completions_logprobs_have_the_legacy_shape() {
    let model = tiny_model();
    let piece = |id: u32| String::from_utf8_lossy(&model.text().token_bytes(id)).into_owned();
    let body = with(
        completion(),
        serde_json::json!({ "max_tokens": 3, "logprobs": 2 }),
    );
    let asked = with(
        chat(),
        serde_json::json!({ "max_tokens": 3, "logprobs": true, "top_logprobs": 2 }),
    );
    let (responses, _) = exchange_with(
        counting(),
        Arc::clone(&model),
        &[(COMPLETIONS, body), (CHAT, asked)],
    );
    let completion = ok_body(&responses[0]);
    let tokens = [piece(1), piece(2), piece(3)];
    let offsets: Vec<usize> = tokens
        .iter()
        .scan(0, |at, token| {
            let start = *at;
            *at += token.chars().count();
            Some(start)
        })
        .collect();
    let top: Vec<serde_json::Value> = [1u32, 2, 3]
        .iter()
        .map(|&id| {
            let mut map = serde_json::Map::new();
            // Token 3 is both the pick and the runner-up of the third step: one key.
            map.insert(piece(id), serde_json::json!(-0.5));
            map.entry(piece(3)).or_insert(serde_json::json!(-1.5));
            serde_json::Value::Object(map)
        })
        .collect();
    assert_eq!(
        completion["choices"][0]["logprobs"],
        serde_json::json!({
            "tokens": tokens,
            "token_logprobs": [-0.5, -0.5, -0.5],
            "top_logprobs": top,
            "text_offset": offsets,
        }),
        "{completion}"
    );
    let chat = ok_body(&responses[1]);
    let content = chat["choices"][0]["logprobs"]["content"]
        .as_array()
        .unwrap_or_else(|| panic!("chat logprobs keep the content array: {chat}"));
    assert_eq!(content.len(), 3, "{chat}");
}

/// POOT-1687: every sampling float on `/v1/completions` and `/v1/chat/completions` (streamed or not)
/// must be finite in `f32`, the sampler's own number type. JSON parses `1e39` and `-1e39` as finite
/// `f64`, which overflow to `+-inf` in `f32` and split the host and device samplers; each is refused at
/// the request boundary with a 400 naming the field, while a finite `f32` near `f32::MAX` succeeds.
/// Mutation: deserialize bare `f32` instead of `FiniteF32` in `SamplingParams::read`; the requests are
/// accepted as `200 OK`.
#[test]
fn a_non_finite_sampling_number_is_refused_naming_its_field() {
    let scalar_fields = [
        "presence_penalty",
        "frequency_penalty",
        "repetition_penalty",
        "temperature",
        "top_p",
        "min_p",
    ];
    let mut cases: Vec<(&str, String, Vec<String>)> = Vec::new();
    for field in scalar_fields {
        let named = format!("`{field}`:");
        for literal in ["1e39", "-1e39", "3.5e38"] {
            for stream in [false, true] {
                cases.push((
                    COMPLETIONS,
                    format!(r#"{{"prompt":"a","stream":{stream},"{field}":{literal}}}"#),
                    vec![named.clone()],
                ));
                cases.push((
                    CHAT,
                    format!(
                        r#"{{"messages":[{{"role":"user","content":"a"}}],"stream":{stream},"{field}":{literal}}}"#
                    ),
                    vec![named.clone()],
                ));
            }
        }
    }
    for literal in ["1e39", "-1e39", "3.5e38"] {
        for stream in [false, true] {
            cases.push((
                COMPLETIONS,
                format!(r#"{{"prompt":"a","stream":{stream},"logit_bias":{{"5":{literal}}}}}"#),
                vec!["`logit_bias`:".to_string()],
            ));
            cases.push((
                CHAT,
                format!(
                    r#"{{"messages":[{{"role":"user","content":"a"}}],"stream":{stream},"logit_bias":{{"5":{literal}}}}}"#
                ),
                vec!["`logit_bias`:".to_string()],
            ));
        }
    }
    let borrowed: Vec<(&str, String, Vec<&str>)> = cases
        .iter()
        .map(|(path, body, needles)| {
            (
                *path,
                body.clone(),
                needles.iter().map(String::as_str).collect(),
            )
        })
        .collect();
    for (path, body, needles) in &borrowed {
        assert_refused(&[(*path, body.clone(), needles.as_slice())]);
    }

    // Control just inside finite f32 (`f32::MAX` is ~3.4028235e38): accepted and served.
    let (responses, events) = exchange(&[(
        COMPLETIONS,
        serde_json::from_str(r#"{"prompt":"a","max_tokens":1,"temperature":3.4e38,"seed":7}"#)
            .unwrap(),
    )]);
    assert_eq!(
        status_line(&responses[0]),
        "HTTP/1.1 200 OK",
        "{}",
        responses[0]
    );
    assert!(!events.is_empty());
}
