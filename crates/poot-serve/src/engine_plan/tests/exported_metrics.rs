//! The exposition of a server that has served one request (POOT-1259): the production loop and HTTP
//! handler over the fixture device, so every startup and step gauge is the one production wrote.

use std::net::Shutdown;

use super::on_the_loop::Running;
use super::*;
use crate::metrics::Metrics;
use crate::tests::exposition::{assert_exported_set, assert_written_after_one_request, series};
use crate::types::Served;

/// One request over its own connection through the production `handle`: the whole response.
fn exchange(served: &Served, metrics: &Metrics, method: &str, path: &str, body: &str) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let mut client = TcpStream::connect(listener.local_addr().unwrap()).expect("connect");
    client
        .set_read_timeout(Some(Duration::from_secs(60)))
        .expect("bound the read");
    let (server, _) = listener.accept().expect("accept");
    write!(
        client,
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .expect("write request");
    client.shutdown(Shutdown::Write).expect("end the request");
    let policy = LoraAdminPolicy::from_configured_key(IpAddr::from([127, 0, 0, 1]), None)
        .expect("loopback policy");
    // A response of a few frames fits the socket buffer, so the handler finishes before it is read.
    handle(
        server,
        std::time::Instant::now(),
        served,
        &EngineHealth::starting(),
        metrics,
        &crate::tests::test_limits(),
        &policy,
    )
    .expect("handled");
    let mut response = String::new();
    client.read_to_string(&mut response).expect("read response");
    response
}

/// SC-001: after one served request `poot_requests_total` is 1, and every series of the exposition
/// reads non-zero or is one of the named true zeros (`ZERO_AFTER_ONE_REQUEST`, each of which
/// `every_series_that_reads_zero_is_written_when_its_event_happens` drives off zero). A series that
/// nothing writes fails here by name. The request streams, so the time-to-first-token and inter-token
/// histograms are observed too.
///
/// Mutation: stop counting in `InFlight::enter`; `poot_requests_total` reads 0 and the row goes red.
#[test]
fn after_one_served_request_every_exported_series_is_counted_or_a_true_zero() {
    let engine = Running::start(fixture_model(), None, None);
    let response = exchange(
        &engine.served,
        &engine.metrics,
        "POST",
        "/v1/completions",
        r#"{"prompt":"a","max_tokens":4,"temperature":0,"ignore_eos":true,"stream":true}"#,
    );
    assert!(response.contains("data: [DONE]"), "{response}");
    let metrics = engine.stop();

    let (served, _queue) = crate::tests::served_over(fixture_model(), 1);
    let response = exchange(&served, &metrics, "GET", "/metrics/prometheus", "");
    let (_, exposition) = response.split_once("\r\n\r\n").expect("a body");
    assert_written_after_one_request(exposition);
}

/// A server with no paged KV pool (an encoder workload, `kv_total_blocks == 0`) still exports the full
/// Prometheus sample set, including `poot_kv_cache_usage_ratio`, `poot_kv_cache_blocks_used` and
/// `poot_kv_cache_blocks_total`, reading 0.
///
/// Mutation: omit the `poot_kv_cache_*` series in `Metrics::prometheus` when `kv_total_blocks == 0`; the
/// exact-set assertion fails naming the missing KV series.
#[test]
fn a_server_with_no_kv_pool_still_exports_the_kv_series_at_zero() {
    let model = crate::tests::encoder_routes::encoder_handle(None);
    let engine = Running::start(Arc::clone(&model), None, None);
    let response = exchange(
        &engine.served,
        &engine.metrics,
        "POST",
        "/v1/embeddings",
        r#"{"input":"a"}"#,
    );
    assert!(
        response.starts_with("HTTP/1.1 200 OK"),
        "embeddings failed: {response}"
    );
    let metrics = engine.stop();

    let (served, _queue) = crate::tests::served_over(model, 1);
    let prom_response = exchange(&served, &metrics, "GET", "/metrics/prometheus", "");
    let (_, exposition) = prom_response.split_once("\r\n\r\n").expect("a body");
    assert_exported_set(exposition);
    let exported = series(exposition);
    for name in [
        "poot_kv_cache_blocks_total",
        "poot_kv_cache_blocks_used",
        "poot_kv_cache_usage_ratio",
        "poot_gpu_kv_cache_bytes",
    ] {
        assert_eq!(exported.get(name), Some(&0.0), "{name} in:\n{exposition}");
    }

    let json_response = exchange(&served, &metrics, "GET", "/metrics", "");
    let (_, json_body) = json_response.split_once("\r\n\r\n").expect("a body");
    let json: serde_json::Value = serde_json::from_str(json_body).expect("metrics json");
    assert_eq!(json["kv_cache_blocks_total"], 0, "{json}");
    assert_eq!(json["kv_cache_blocks_used"], 0, "{json}");
    assert_eq!(json["kv_cache_usage"], 0.0, "{json}");
}
