//! In-process OpenAPI-validated RunPod REST v2 mock server (`tiny_http` on `127.0.0.1:0`) and `SimEnv`
//! isolation seam (design 9.3, SC-010).
//!
//! Every request received and every response emitted is validated against the committed OpenAPI snapshot in
//! [`super::openapi::OpenApiSpec`]. `SimEnv` carries no API key field, never invokes `runpod_api_key`, and
//! refuses any non-loopback base URL.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};
use std::thread::JoinHandle;
use std::time::Duration;

use serde_json::{Value, json};
use tiny_http::{Header, Response, Server};

use crate::clock::Clock;
use crate::runpod::{RunPod, RunpodError};

/// Typed errors starting or connecting to the in-process RunPod REST v2 mock server.
#[derive(Debug, thiserror::Error)]
pub(crate) enum MockServerError {
    #[error("bind mock v2 HTTP server")]
    Bind(#[source] Box<dyn std::error::Error + Send + Sync>),
    #[error("mock v2 server has no TCP address")]
    NoTcpAddress,
    #[error("spawn mock v2 HTTP server thread")]
    SpawnThread(#[source] std::io::Error),
    #[error(transparent)]
    Client(#[from] RunpodError),
}

use super::openapi::OpenApiSpec;
use super::world::{DeleteCause, SimBench, SimPod, SimPodStatus, SimWorld, WorldFault};

/// The bearer key only the durable-key client (the watchdog's sops-nix `EnvironmentFile` counterpart)
/// sends: while `key_lost` is in force every other bearer is answered 401 (scenario aa).
pub(crate) const DURABLE_SIM_KEY: &str = "sim-durable-key";

/// Isolated simulate-mode environment: owns a [`SimWorld`] and its loopback [`MockV2Server`].
///
/// Has no API key field and never reads `RUNPOD_API_KEY` (design 9.3 finding 11.6).
pub(crate) struct SimEnv {
    world: Arc<SimWorld>,
    server: MockV2Server,
}

impl SimEnv {
    pub(crate) fn start(world: Arc<SimWorld>) -> Result<Self, MockServerError> {
        let server = MockV2Server::start(Arc::clone(&world))?;
        Ok(Self { world, server })
    }

    pub(crate) fn world(&self) -> &Arc<SimWorld> {
        &self.world
    }

    /// Replace the active [`SimWorld`] served by this loopback mock server without rebinding TCP sockets.
    pub(crate) fn swap_world(&mut self, world: Arc<SimWorld>) {
        self.server.set_world(Arc::clone(&world));
        self.world = world;
    }

    pub(crate) fn base_url(&self) -> &str {
        self.server.base_url()
    }

    /// Build a real [`RunPod`] client pointed at this loopback mock and wired to `SimClock` for 429 pacing.
    /// Never reads `RUNPOD_API_KEY` and refuses non-loopback origins.
    pub(crate) fn client(&self) -> Result<RunPod, RunpodError> {
        RunPod::with_sim_base(self.base_url(), Arc::new(self.world.clock()))
    }

    /// The client of a process that holds the durable key (design 4.5, Q8): while the environment key is
    /// lost, only this one still answers (scenario aa's watchdog pass and the harness's own
    /// end-of-scenario billing reads).
    pub(crate) fn durable_client(&self) -> Result<RunPod, RunpodError> {
        RunPod::with_sim_base_key(
            self.base_url(),
            Arc::new(self.world.clock()),
            DURABLE_SIM_KEY.to_string(),
        )
    }
}

/// In-process `tiny_http` server implementing the 8 RunPod REST v2 endpoints against a [`SimWorld`].
pub(crate) struct MockV2Server {
    base_url: String,
    world_slot: Arc<RwLock<Arc<SimWorld>>>,
    stop: Arc<AtomicBool>,
    server: Arc<Server>,
    thread: Option<JoinHandle<()>>,
}

impl MockV2Server {
    pub(crate) fn start(world: Arc<SimWorld>) -> Result<Self, MockServerError> {
        let server = Arc::new(Server::http("127.0.0.1:0").map_err(MockServerError::Bind)?);
        let addr = server
            .server_addr()
            .to_ip()
            .ok_or(MockServerError::NoTcpAddress)?;
        let base_url = format!("http://{addr}/v2");
        let world_slot = Arc::new(RwLock::new(world));
        let stop = Arc::new(AtomicBool::new(false));
        let srv_thread = Arc::clone(&server);
        let stop_thread = Arc::clone(&stop);
        let world_thread = Arc::clone(&world_slot);

        let thread = std::thread::Builder::new()
            .name("poot-sim-mock-v2".to_string())
            .spawn(move || {
                while !stop_thread.load(Ordering::SeqCst) {
                    let req = match srv_thread.recv_timeout(Duration::from_millis(50)) {
                        Ok(Some(req)) => req,
                        Ok(None) => continue,
                        Err(_) => break,
                    };
                    if stop_thread.load(Ordering::SeqCst) {
                        break;
                    }
                    let current_world = Arc::clone(&world_thread.read().unwrap());
                    handle_request(&current_world, req);
                }
            })
            .map_err(MockServerError::SpawnThread)?;

        Ok(Self {
            base_url,
            world_slot,
            stop,
            server,
            thread: Some(thread),
        })
    }

    pub(crate) fn set_world(&self, world: Arc<SimWorld>) {
        *self.world_slot.write().unwrap() = world;
    }

    pub(crate) fn base_url(&self) -> &str {
        &self.base_url
    }
}

impl Drop for MockV2Server {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        self.server.unblock();
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

struct WireReply {
    status: u16,
    content_type: Option<&'static str>,
    body: Option<Value>,
    extra_headers: Vec<(String, String)>,
}

impl WireReply {
    fn json(status: u16, body: Value) -> Self {
        Self {
            status,
            content_type: Some("application/json"),
            body: Some(body),
            extra_headers: Vec::new(),
        }
    }

    fn sse(body: String) -> Self {
        Self {
            status: 200,
            content_type: Some("text/event-stream"),
            body: Some(Value::String(body)),
            extra_headers: vec![
                ("Cache-Control".to_string(), "no-cache".to_string()),
                ("X-Accel-Buffering".to_string(), "no".to_string()),
            ],
        }
    }

    fn no_content() -> Self {
        Self {
            status: 204,
            content_type: None,
            body: None,
            extra_headers: Vec::new(),
        }
    }

    fn problem(status: u16, title: &str, detail: &str, errors: Option<Vec<String>>) -> Self {
        let mut doc = json!({
            "title": title,
            "status": status,
            "detail": detail,
        });
        if let Some(errs) = errors
            && !errs.is_empty()
        {
            doc["errors"] = json!(errs);
        }
        Self {
            status,
            content_type: Some("application/problem+json"),
            body: Some(doc),
            extra_headers: Vec::new(),
        }
    }

    fn with_header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.extra_headers.push((name.into(), value.into()));
        self
    }
}

fn split_url(url: &str) -> (&str, Vec<(String, String)>) {
    let (path, raw_query) = match url.split_once('?') {
        Some((p, q)) => (p, q),
        None => (url, ""),
    };
    let mut query = Vec::new();
    for pair in raw_query.split('&').filter(|s| !s.is_empty()) {
        let (k, v) = match pair.split_once('=') {
            Some((k, v)) => (percent_decode(k), percent_decode(v)),
            None => (percent_decode(pair), String::new()),
        };
        query.push((k, v));
    }
    (path, query)
}

fn percent_decode(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 3])
            && let Ok(val) = u8::from_str_radix(hex, 16)
        {
            out.push(val);
            i += 3;
            continue;
        }
        if bytes[i] == b'+' {
            out.push(b' ');
        } else {
            out.push(bytes[i]);
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn handle_request(world: &Arc<SimWorld>, mut req: tiny_http::Request) {
    let method = req.method().as_str().to_string();
    let full_url = req.url().to_string();
    let (path, query) = split_url(&full_url);
    let path = path.to_string();
    let bearer = req
        .headers()
        .iter()
        .find(|h| {
            h.field
                .as_str()
                .as_str()
                .eq_ignore_ascii_case("authorization")
        })
        .and_then(|h| h.value.as_str().strip_prefix("Bearer "))
        .map(str::to_string);

    let mut raw_body = String::new();
    let _ = req.as_reader().read_to_string(&mut raw_body);
    let parsed_body: Option<Value> = if raw_body.trim().is_empty() {
        None
    } else {
        match serde_json::from_str::<Value>(&raw_body) {
            Ok(v) => Some(v),
            Err(e) => {
                let reply = WireReply::problem(
                    422,
                    "Unprocessable Entity",
                    "invalid JSON request body",
                    Some(vec![e.to_string()]),
                );
                send_reply(world, req, &method, &path, reply);
                return;
            }
        }
    };

    // Synchronize virtual world state (billing, faults, dead-man deadlines) before routing.
    world.sync();
    let spec = OpenApiSpec::bundled();

    // 1. In-process OpenAPI request validation (SC-010; always enabled).
    if let Err(err) = spec.validate_request(&method, &path, &query, parsed_body.as_ref()) {
        world.state().contract_violations.extend(
            err.violations
                .iter()
                .map(|e| format!("request {method} {path}: {e}")),
        );
        let reply = WireReply::problem(
            422,
            "Unprocessable Entity",
            "request failed OpenAPI contract validation",
            Some(err.violations),
        );
        send_reply(world, req, &method, &path, reply);
        return;
    }

    // 2. Dispatch request against SimWorld.
    let reply = dispatch(
        world,
        &method,
        &path,
        &query,
        parsed_body,
        bearer.as_deref(),
    );

    // 3. In-process OpenAPI response validation (SC-010; always enabled).
    validate_and_record_response(world, spec, &method, &path, &reply);

    send_reply(world, req, &method, &path, reply);
}

fn validate_and_record_response(
    world: &SimWorld,
    spec: &OpenApiSpec,
    method: &str,
    path: &str,
    reply: &WireReply,
) {
    if let Err(err) = spec.validate_response(
        method,
        path,
        reply.status,
        reply.content_type,
        reply.body.as_ref(),
    ) {
        world.state().contract_violations.extend(
            err.violations
                .iter()
                .map(|e| format!("response {method} {path} ({}): {e}", reply.status)),
        );
    }
}

fn send_reply(
    _world: &Arc<SimWorld>,
    req: tiny_http::Request,
    _method: &str,
    _path: &str,
    reply: WireReply,
) {
    let body_bytes = match (reply.content_type, reply.body) {
        (Some("text/event-stream"), Some(Value::String(text))) => text.into_bytes(),
        (_, Some(v)) => serde_json::to_vec(&v).unwrap_or_default(),
        (_, None) => Vec::new(),
    };
    let mut response = Response::from_data(body_bytes).with_status_code(reply.status);
    if let Some(ct) = reply.content_type
        && let Ok(h) = Header::from_bytes("Content-Type", ct)
    {
        response = response.with_header(h);
    }
    if let Ok(h) = Header::from_bytes("RateLimit", "limit=100, remaining=99, reset=60") {
        response = response.with_header(h);
    }
    if let Ok(h) = Header::from_bytes("RateLimit-Policy", "100;w=60") {
        response = response.with_header(h);
    }
    if let Ok(h) = Header::from_bytes("Connection", "close") {
        response = response.with_header(h);
    }
    for (k, v) in reply.extra_headers {
        if let Ok(h) = Header::from_bytes(k.as_bytes(), v.as_bytes()) {
            response = response.with_header(h);
        }
    }
    let _ = req.respond(response);
}

fn dispatch(
    world: &Arc<SimWorld>,
    method: &str,
    path: &str,
    query: &[(String, String)],
    body: Option<Value>,
    bearer: Option<&str>,
) -> WireReply {
    let tick = world.clock().monotonic();
    let now = world.clock().now();
    let now_secs = tick.as_secs();
    let mut st = world.state();

    // Check key-lost fault: the environment key is gone after a reboot (401 on any route), while the
    // watchdog's durable sops-nix key still answers (design 4.5, Q8; scenario aa).
    if st.key_lost && bearer != Some(DURABLE_SIM_KEY) {
        return WireReply::problem(401, "Unauthorized", "API key revoked or missing", None);
    }

    // Check one-shot / counted fault injections (`retry_after` and `http_status`).
    for fault in &mut st.faults {
        match fault {
            WorldFault::RetryAfter {
                at_secs,
                seconds,
                remaining,
            } if *remaining > 0 && now_secs >= *at_secs => {
                *remaining -= 1;
                let secs = *seconds;
                return WireReply::problem(429, "Too Many Requests", "rate limit exceeded", None)
                    .with_header("Retry-After", secs.to_string());
            }
            WorldFault::HttpStatus {
                at_secs,
                method: fmethod,
                path_prefix,
                status,
                remaining,
                detail,
            } if *remaining > 0
                && now_secs >= *at_secs
                && fmethod.eq_ignore_ascii_case(method)
                && path.starts_with(path_prefix.as_str()) =>
            {
                *remaining -= 1;
                let code = *status;
                let msg = detail.clone();
                return WireReply::problem(code, status_title(code), &msg, None);
            }
            _ => {}
        }
    }

    match (method, path) {
        ("GET", "/v2/billing/balance") => WireReply::json(200, st.balance_json()),
        ("GET", "/v2/account/limits") => WireReply::json(200, st.limits_json()),
        ("GET", "/v2/catalog/gpus") => WireReply::json(200, st.catalog_json()),
        ("GET", "/v2/billing/pods") => {
            let pod_id = query
                .iter()
                .find(|(k, _)| k == "podId")
                .map(|(_, v)| v.as_str());
            let gpu_type = query
                .iter()
                .find(|(k, _)| k == "gpuTypeId")
                .map(|(_, v)| v.as_str());
            let bucket = query
                .iter()
                .find(|(k, _)| k == "bucketSize")
                .map(|(_, v)| v.as_str())
                .unwrap_or("day");
            WireReply::json(200, st.pod_billing_json(now, pod_id, gpu_type, bucket))
        }
        ("POST", "/v2/pods") => {
            let Some(req_body) = body else {
                return WireReply::problem(422, "Unprocessable Entity", "missing body", None);
            };
            st.create_bodies.push(req_body.clone());

            let name = req_body["name"].as_str().unwrap_or("pod").to_string();
            let image = req_body["image"].as_str().unwrap_or("img").to_string();
            let cloud = req_body
                .get("cloud")
                .and_then(Value::as_str)
                .unwrap_or("SECURE")
                .to_string();
            let gpu_id = req_body["gpu"]["id"]
                .as_str()
                .unwrap_or("NVIDIA GeForce RTX 3090")
                .to_string();
            let gpu_count = req_body["gpu"]
                .get("count")
                .and_then(Value::as_u64)
                .unwrap_or(1) as u32;
            let min_cuda_req = req_body["gpu"]
                .get("minCudaVersion")
                .and_then(Value::as_str)
                .map(String::from);
            let disk_gb = req_body.get("disk").and_then(Value::as_u64).unwrap_or(40) as u32;
            let ports: Vec<String> = req_body
                .get("ports")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(Value::as_str)
                        .map(String::from)
                        .collect()
                })
                .unwrap_or_default();
            let env: HashMap<String, String> = req_body
                .get("env")
                .and_then(Value::as_object)
                .map(|obj| {
                    obj.iter()
                        .filter_map(|(k, v)| Some((k.clone(), v.as_str()?.to_string())))
                        .collect()
                })
                .unwrap_or_default();
            let has_network_volume = req_body
                .get("mounts")
                .and_then(|m| m.get("network"))
                .and_then(Value::as_array)
                .is_some_and(|a| !a.is_empty());

            // Check prepaid zero balance -> 402.
            if st.billing_mode == "PREPAID" && st.balance_usd <= 0.0 {
                return WireReply::problem(
                    402,
                    "Payment Required",
                    "insufficient account balance",
                    None,
                );
            }

            // Check capacity drought -> 400 with RunPod's documented no-capacity message.
            if st.in_capacity_drought(now_secs, &gpu_id, &cloud) {
                return WireReply::problem(
                    400,
                    "Bad Request",
                    "There are no instances available with the requested specifications",
                    None,
                );
            }

            // Look up price & CUDA from catalog.
            let Some(offer) = st
                .catalog
                .iter()
                .find(|g| g.id == gpu_id || g.name == gpu_id)
                .cloned()
            else {
                return WireReply::problem(400, "Bad Request", "unknown GPU type requested", None);
            };
            let Some(unit_price) = offer.price_for_cloud(&cloud) else {
                return WireReply::problem(
                    400,
                    "Bad Request",
                    "There are no instances available with the requested specifications",
                    None,
                );
            };
            if let Some(req_cuda) = min_cuda_req.as_deref()
                && let (Ok(floor), Ok(host_cuda)) = (
                    req_cuda.parse::<crate::cuda::CudaVersion>(),
                    offer.cuda_version.parse::<crate::cuda::CudaVersion>(),
                )
                && host_cuda < floor
            {
                return WireReply::problem(
                    400,
                    "Bad Request",
                    "There are no instances available with the requested specifications",
                    None,
                );
            }
            let cost_per_hr = unit_price * f64::from(gpu_count);

            // Check `create_500_but_created` fault: create the pod AND return 500!
            let mut ambiguous_500_lag = None;
            for fault in &mut st.faults {
                if let WorldFault::Create500ButCreated {
                    at_secs,
                    listing_lag_secs,
                    remaining,
                } = fault
                    && *remaining > 0
                    && now_secs >= *at_secs
                {
                    *remaining -= 1;
                    ambiguous_500_lag = Some(*listing_lag_secs);
                    break;
                }
            }

            let profile = if st.next_pod_profiles.is_empty() {
                st.default_profile.clone()
            } else {
                st.next_pod_profiles.remove(0)
            };
            st.next_pod_seq += 1;
            let seq = st.next_pod_seq;
            let pod_id = format!("simpod-{seq}");
            let deadline_unix = env
                .get("POOT_DEADLINE_UNIX")
                .and_then(|s| s.parse::<i64>().ok());
            let max_age_unix = env
                .get("POOT_MAX_AGE_UNIX")
                .and_then(|s| s.parse::<i64>().ok());
            let running_at_tick =
                tick.saturating_add(Duration::from_secs(profile.running_after_secs));
            let ssh_publish_tick = profile
                .ssh_publish_after_secs
                .map(|s| tick.saturating_add(Duration::from_secs(s)));
            let listing_lag = ambiguous_500_lag.unwrap_or(profile.listing_lag_secs);
            let visible_after_tick = tick.saturating_add(Duration::from_secs(listing_lag));

            // Schedule virtual wakeup ticks for boot, SSH publish, listing visibility, and pod-side deadline.
            let clock = world.clock();
            clock.schedule_event(running_at_tick);
            if let Some(ssh_tick) = ssh_publish_tick {
                clock.schedule_event(ssh_tick);
            }
            if listing_lag > 0 {
                clock.schedule_event(visible_after_tick);
            }
            if let Some(limit) = match (deadline_unix, max_age_unix) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (a, b) => a.or(b),
            } {
                let delta = (limit - now.as_secs()).max(0) as u64;
                clock.schedule_event(tick.saturating_add(Duration::from_secs(delta)));
            }

            let pod = SimPod {
                id: pod_id,
                name,
                status: SimPodStatus::Provisioning,
                image,
                gpu_id: offer.id,
                gpu_count,
                cloud,
                disk_gb,
                ports,
                env,
                data_center_id: "EU-RO-1".to_string(),
                cuda_version: offer.cuda_version,
                cost_per_hr,
                created_at: now,
                created_tick: tick,
                running_at_tick,
                started_at: None,
                ssh_publish_tick,
                visible_after_tick,
                ssh_host: profile
                    .ssh_host
                    .clone()
                    .unwrap_or_else(|| format!("198.51.100.{}", (seq % 250) + 1)),
                ssh_port: 40000 + (seq as u16 % 10000),
                deadline_unix,
                max_age_unix,
                deleted_at: None,
                deleted_by: None,
                delete_requests: 0,
                ghost_after_reads: profile.ghost_after_reads,
                get_reads: 0,
                is_ghost: false,
                bills_balance: true,
                compute_billed_usd: 0.0,
                disk_billed_usd: 0.0,
                compute_billed_ms: 0,
                last_billed_at: now,
                gpu_healthy: true,
                vram_free_pct: 99.0,
                disk_free_gb: u64::from(disk_gb).saturating_sub(5),
                uplink_mbps: profile.uplink_mbps,
                hardware: profile.hardware,
                cached_uploads: HashMap::new(),
                sessions: HashMap::new(),
                completed_sets: Vec::new(),
                exec_duration: Duration::from_secs(profile.exec_duration_secs),
                sweep_duration: Duration::from_secs(profile.sweep_duration_secs),
                exec_exit_code: 0,
                exec_stdout: "ok\n".to_string(),
                has_network_volume,
                bench: SimBench {
                    knobs: profile.bench,
                    ..SimBench::default()
                },
            };
            let reply_json = pod.to_v2_json(tick, false);
            st.pods.push(pod);

            if ambiguous_500_lag.is_some() {
                WireReply::problem(
                    500,
                    "Internal Server Error",
                    "upstream timeout after pod allocation",
                    None,
                )
            } else {
                WireReply::json(201, reply_json)
            }
        }
        ("GET", "/v2/pods") => {
            if st.list_fails_until.is_some_and(|until| tick < until) {
                return WireReply::problem(
                    503,
                    "Service Unavailable",
                    "pod list temporarily unavailable",
                    None,
                );
            }
            let offset: usize = query
                .iter()
                .find(|(k, _)| k == "cursor")
                .and_then(|(_, v)| v.strip_prefix("p:"))
                .and_then(|n| n.parse::<usize>().ok())
                .unwrap_or(0);
            let limit: usize = query
                .iter()
                .find(|(k, _)| k == "limit")
                .and_then(|(_, v)| v.parse::<usize>().ok())
                .unwrap_or(st.list_page_size)
                .max(1);
            let visible: Vec<Value> = st
                .pods
                .iter()
                .filter(|p| p.is_live_for_list(tick))
                .map(|p| p.to_v2_json(tick, false))
                .collect();
            let end = offset.saturating_add(limit).min(visible.len());
            let slice = if offset < visible.len() {
                visible[offset..end].to_vec()
            } else {
                Vec::new()
            };
            let has_next = end < visible.len();
            let next_cursor = has_next.then(|| format!("p:{end}"));
            WireReply::json(
                200,
                json!({
                    "pods": slice,
                    "pagination": {
                        "hasNextPage": has_next,
                        "nextCursor": next_cursor,
                    }
                }),
            )
        }
        ("GET", p) if pod_logs_id_from_path(p).is_some() => {
            let id = pod_logs_id_from_path(p).unwrap();
            let Some(pod) = st.pods.iter().find(|pod| pod.id == id) else {
                return WireReply::problem(404, "Not Found", "pod not found", None);
            };
            let source = query
                .iter()
                .find(|(k, _)| k == "source")
                .map(|(_, v)| v.as_str())
                .unwrap_or("container");
            let ts = now.iso();
            let line = format!(
                "[poot-deadman] pod_id={} status={} deadline={:?} max_age={:?}",
                pod.id,
                pod.status.as_str(),
                pod.deadline_unix,
                pod.max_age_unix
            );
            let event = json!({
                "ts": ts,
                "source": source,
                "line": line,
            });
            WireReply::sse(format!("id: {ts}/000000000001\ndata: {event}\n\n"))
        }
        ("GET", p) if pod_id_from_path(p).is_some() => {
            let id = pod_id_from_path(p).unwrap();
            let Some(pod) = st.pods.iter_mut().find(|pod| pod.id == id) else {
                return WireReply::problem(404, "Not Found", "pod not found", None);
            };
            pod.get_reads += 1;
            if let Some(after) = pod.ghost_after_reads
                && pod.get_reads >= after
            {
                pod.is_ghost = true;
                pod.status = SimPodStatus::Terminated;
                if pod.deleted_at.is_none() {
                    pod.deleted_at = Some(now);
                    pod.deleted_by = Some(DeleteCause::Ghost);
                }
            }
            if pod.is_ghost || pod.status == SimPodStatus::Terminated {
                return WireReply::problem(404, "Not Found", "pod not found", None);
            }
            WireReply::json(200, pod.to_v2_json(tick, true))
        }
        ("DELETE", p) if pod_id_from_path(p).is_some() => {
            let id = pod_id_from_path(p).unwrap();
            if st.delete_refused_until.is_some_and(|until| tick < until) {
                return WireReply::problem(
                    500,
                    "Internal Server Error",
                    "delete temporarily refused",
                    None,
                );
            }
            let Some(pod) = st.pods.iter_mut().find(|pod| pod.id == id) else {
                return WireReply::problem(404, "Not Found", "pod not found", None);
            };
            pod.delete_requests += 1;
            if pod.is_ghost || pod.status == SimPodStatus::Terminated {
                return WireReply::problem(404, "Not Found", "pod already terminated", None);
            }
            pod.status = SimPodStatus::Terminated;
            pod.deleted_at = Some(now);
            pod.deleted_by = Some(DeleteCause::ApiDelete);
            WireReply::no_content()
        }
        _ => WireReply::problem(404, "Not Found", "unknown route", None),
    }
}

fn pod_id_from_path(path: &str) -> Option<&str> {
    path.strip_prefix("/v2/pods/")
        .filter(|id| !id.is_empty() && !id.contains('/'))
}

fn pod_logs_id_from_path(path: &str) -> Option<&str> {
    path.strip_prefix("/v2/pods/")?
        .strip_suffix("/logs")
        .filter(|id| !id.is_empty() && !id.contains('/'))
}

fn status_title(code: u16) -> &'static str {
    match code {
        400 => "Bad Request",
        401 => "Unauthorized",
        402 => "Payment Required",
        403 => "Forbidden",
        404 => "Not Found",
        409 => "Conflict",
        413 => "Payload Too Large",
        422 => "Unprocessable Entity",
        429 => "Too Many Requests",
        500 => "Internal Server Error",
        503 => "Service Unavailable",
        _ => "Error",
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use crate::db::Db;
    use crate::runpod::{
        CloudType, CreateSpec, SpendGuard, SpendLimits, SpendPolicy, ensure_loopback_base,
    };
    use crate::workflow::PodCreate;

    /// Design 9.3 isolation test 1: simulate mode runs with `RUNPOD_API_KEY` set to a sentinel and never
    /// invokes `runpod_api_key()`.
    #[test]
    fn simulate_mode_never_reads_runpod_api_key() {
        let before = crate::workflow::api_key_read_count();
        let world = SimWorld::new(11, 20.0);
        let env = SimEnv::start(Arc::clone(&world)).unwrap();
        let client = env.client().unwrap();
        let bal = client.balance().unwrap();
        assert_eq!(bal.amount, 20.0);
        let _ = client.list_pods().unwrap();
        let _ = client.gpu_catalog().unwrap();
        let _ = client.spend_rate().unwrap();
        let _ = client.pod_billing(None, Some("hour")).unwrap();
        let after = crate::workflow::api_key_read_count();
        assert_eq!(
            before, after,
            "SimEnv must never call runpod_api_key (before={before}, after={after})"
        );
        assert!(
            world.state().contract_violations.is_empty(),
            "unexpected contract violations: {:?}",
            world.state().contract_violations
        );
    }

    /// Design 9.3 isolation test 2: simulate mode refuses any non-loopback base URL.
    #[test]
    fn simulate_mode_refuses_non_loopback_base_url() {
        let clock: Arc<dyn crate::runpod::RateClock> = Arc::new(SimWorld::new(1, 10.0).clock());
        for bad in [
            "https://api.runpod.io/v2",
            "http://192.0.2.10:8080/v2",
            "http://127.0.0.1@evil.example/v2",
            "ftp://127.0.0.1:8080/v2",
        ] {
            let err = RunPod::with_sim_base(bad, Arc::clone(&clock))
                .err()
                .expect("non-loopback base URL must be refused");
            assert!(
                format!("{err:#}").contains("refuses non-loopback")
                    || format!("{err:#}").contains("must use http or https"),
                "{bad}: {err:#}"
            );
        }
        assert!(ensure_loopback_base("http://127.0.0.1:12345/v2").is_ok());
        assert!(ensure_loopback_base("http://localhost:12345/v2").is_ok());
        assert!(ensure_loopback_base("http://[::1]:12345/v2").is_ok());
    }

    /// SC-010 end-to-end over HTTP: an unknown create field (`minDownloadMbps`) AND a response missing a
    /// required field both fail contract validation in the live mock v2 server.
    #[test]
    fn sc010_mock_v2_rejects_unknown_create_field_and_flags_incomplete_response() {
        let world = SimWorld::new(7, 25.0);
        let env = SimEnv::start(Arc::clone(&world)).unwrap();

        // 1. Unknown create field `minDownloadMbps` -> HTTP 422 + contract violation logged.
        let http = reqwest::blocking::Client::builder()
            .no_proxy()
            .build()
            .unwrap();
        let bad_body = json!({
            "name": "poot-orch-test-i1",
            "image": "ghcr.io/kikijiki/poot-bench:latest",
            "gpu": { "id": "NVIDIA GeForce RTX 3090", "count": 1 },
            "cloud": "COMMUNITY",
            "disk": 40,
            "ports": ["22/tcp"],
            "env": {},
            "minDownloadMbps": 1000
        });
        let resp = http
            .post(format!("{}/pods", env.base_url()))
            .json(&bad_body)
            .send()
            .unwrap();
        assert_eq!(resp.status().as_u16(), 422);
        assert!(
            world
                .state()
                .contract_violations
                .iter()
                .any(|v| v.contains("minDownloadMbps")),
            "expected minDownloadMbps violation, got {:?}",
            world.state().contract_violations
        );

        // 2. Live HTTP response violating schema enum (`billingMode`) is caught by MockV2Server.
        world.state().contract_violations.clear();
        world.state().billing_mode = "INVALID_MODE".to_string();
        let _ = env.client().unwrap().balance();
        assert!(
            world
                .state()
                .contract_violations
                .iter()
                .any(|v| v.contains("billingMode")),
            "expected invalid billingMode response violation over HTTP, got {:?}",
            world.state().contract_violations
        );

        // 3. Response missing required `billingMode` is caught by `validate_and_record_response`.
        world.state().contract_violations.clear();
        validate_and_record_response(
            &world,
            OpenApiSpec::bundled(),
            "GET",
            "/v2/billing/balance",
            &WireReply::json(200, json!({ "balanceAmount": 25.0 })),
        );
        assert!(
            world
                .state()
                .contract_violations
                .iter()
                .any(|v| v.contains("billingMode")),
            "expected missing billingMode violation, got {:?}",
            world.state().contract_violations
        );
    }

    /// Cursor pagination + billing endpoint roundtrip through the real `RunPod` client with zero contract
    /// violations.
    #[test]
    fn mock_v2_cursor_pagination_and_billing_pods_conform_to_openapi() {
        let world = SimWorld::new(3, 50.0);
        world.state().list_page_size = 1;
        let env = SimEnv::start(Arc::clone(&world)).unwrap();
        let db = Db::open(":memory:").unwrap();
        let owner = db.pod_owner_prefix().unwrap();
        let clock = world.clock();
        let clock_for_guard = clock.clone();
        let guard = SpendGuard::new(
            env.client().unwrap(),
            &db,
            SpendPolicy {
                budget_usd: 20.0,
                max_burn_usd_per_hour: 5.0,
                max_pod_age: Duration::from_secs(3600),
            },
            SpendLimits::STANDARD,
            move || clock_for_guard.now().as_secs(),
        );
        let empty = HashMap::new();
        let mut ids = Vec::new();
        for run_id in ["r1", "r2", "r3"] {
            let pod = guard
                .create_pod(&CreateSpec {
                    owner: &owner,
                    run_id,
                    class: "NVIDIA GeForce RTX 3090",
                    image: "ghcr.io/kikijiki/poot-bench:latest",
                    gpu_type_id: "NVIDIA GeForce RTX 3090",
                    cloud_type: CloudType::Community,
                    gpu_count: 1,
                    container_disk_gb: 40,
                    ports: &["22/tcp"],
                    env: &empty,
                    network_volume_id: None,
                    data_center_ids: &[],
                    min_cuda_version: None,
                })
                .unwrap();
            ids.push(pod.id);
        }
        clock.advance(Duration::from_secs(600));
        let client = env.client().unwrap();
        let listed = client.list_pods().unwrap();
        assert_eq!(listed.len(), 3, "cursor pagination must return all 3 pods");
        assert!(
            listed.iter().all(|p| p.ssh_endpoint().is_none()),
            "list entries must carry no ssh.direct"
        );
        let single = client.get_pod(&ids[0]).unwrap();
        assert!(
            single.ssh_endpoint().is_some(),
            "GET /v2/pods/{{id}} must expose ssh.direct once RUNNING"
        );
        let billing = client.pod_billing(Some(&ids[0]), Some("hour")).unwrap();
        assert_eq!(billing.records.len(), 1);
        assert!(billing.records[0].gpu_amount > 0.0);
        assert!(billing.records[0].disk_amount > 0.0);
        assert!(
            world.state().contract_violations.is_empty(),
            "zero contract violations expected, got {:?}",
            world.state().contract_violations
        );
    }
}
