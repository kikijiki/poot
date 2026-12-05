//! A Runpod REST v2 contract mock: a loopback server that routes by method and path and answers the shapes the
//! v2 documents (`/billing/balance`, `/account/limits`, `/catalog/gpus`, `/pods`), so the guard is tested through
//! the real client over real HTTP. Every request is recorded as `"<METHOD> <path>"`.

use std::collections::VecDeque;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};
use std::thread;

/// One HTTP reply from [`Mock`], optionally carrying extra headers such as `Retry-After`.
#[derive(Clone)]
pub(crate) struct MockReply {
    pub(crate) status: u16,
    pub(crate) headers: Vec<(String, String)>,
    pub(crate) body: String,
}

impl MockReply {
    pub(crate) fn json(status: u16, body: impl Into<String>) -> Self {
        Self {
            status,
            headers: Vec::new(),
            body: body.into(),
        }
    }

    pub(crate) fn problem(status: u16, detail: &str) -> Self {
        Self::json(
            status,
            format!(r#"{{"title":"Error","status":{status},"detail":"{detail}"}}"#),
        )
    }

    pub(crate) fn rate_limited(retry_after: Option<&str>, detail: &str) -> Self {
        let mut headers = Vec::new();
        if let Some(value) = retry_after {
            headers.push(("Retry-After".to_string(), value.to_string()));
        }
        Self {
            status: 429,
            headers,
            body: format!(r#"{{"title":"Too Many Requests","status":429,"detail":"{detail}"}}"#),
        }
    }
}

type CreateHook = Box<dyn FnMut(&serde_json::Value) -> Option<MockReply> + Send>;

/// What the mock answers with. Tests change it between calls.
pub(crate) struct MockState {
    /// `None` answers the balance read with a 503.
    pub(crate) balance: Option<f64>,
    /// `billingMode` in `GET /v2/billing/balance` (`Some("PREPAID")` by default; `None` omits the field).
    pub(crate) billing_mode: Option<String>,
    pub(crate) spend_rate: f64,
    pub(crate) spend_rate_limit: f64,
    /// `(status, body)` of `POST /v2/pods`.
    pub(crate) create: (u16, String),
    /// Answers for the next creates, before `create`.
    pub(crate) next_creates: VecDeque<(u16, String)>,
    /// Full HTTP replies (including headers) for the next creates, checked before `next_creates`.
    pub(crate) next_create_replies: VecDeque<MockReply>,
    /// Dynamic hook for `POST /v2/pods` receiving the parsed JSON request body; `Some` overrides `next_creates`
    /// and `create`.
    pub(crate) on_create: Option<CreateHook>,
    /// Queued HTTP replies for `GET /v2/billing/balance`.
    pub(crate) next_balances: VecDeque<MockReply>,
    /// Queued HTTP replies for `GET /v2/account/limits`.
    pub(crate) next_limits: VecDeque<MockReply>,
    /// Queued HTTP replies for `GET /v2/catalog/gpus`.
    pub(crate) next_catalogs: VecDeque<MockReply>,
    /// Queued HTTP replies for `GET /v2/pods`.
    pub(crate) next_lists: VecDeque<MockReply>,
    /// Queued HTTP replies for `GET /v2/pods/{id}`.
    pub(crate) next_gets: VecDeque<MockReply>,
    /// Whether the GPU catalog lists `NVIDIA GeForce RTX 3090`.
    pub(crate) catalog_lists_gpu: bool,
    /// Extra JSON GPU entries included in `GET /v2/catalog/gpus`.
    pub(crate) extra_gpus: Vec<String>,
    /// Hourly USD price of `NVIDIA GeForce RTX 3090` in the catalog and in default 201 create answers.
    pub(crate) gpu_price: f64,
    /// `true` closes the connection on `POST /v2/pods` without answering: a create whose outcome is unknown.
    pub(crate) drop_create: bool,
    /// The body of `GET /v2/pods` while the mock rents nothing.
    pub(crate) pods: String,
    /// `Some` makes every create that reaches the mock rent a pod, whatever it answers: `GET /v2/pods` lists
    /// the rented pods under the names the creates asked for, and each is `RUNNING` with an ssh endpoint. A
    /// 201 answer carries the new pod.
    pub(crate) rented: Option<Vec<(String, String)>>,
    /// How many of the next reads of a rented pod answer without an ssh endpoint: a pod still booting.
    pub(crate) booting_reads: u32,
    /// How many of the next `DELETE /v2/pods/{id}` requests fail with 500 instead of deleting the pod.
    pub(crate) fail_deletes: u32,
    /// `true` answers `GET /v2/pods` with a 503.
    pub(crate) list_fails: bool,
    /// Run while `GET /v2/billing/balance` is served: overrides `balance` so a test can model late-posting steps.
    pub(crate) on_balance: Option<Box<dyn FnMut() -> Option<f64> + Send>>,
    /// Run while `GET /v2/account/limits` is served: a test moves its clock here to make that read slow.
    pub(crate) on_limits: Option<Box<dyn FnMut() + Send>>,
    /// How many creates have made a pod: pod ids are `pod-1`, `pod-2`, and so on, never reused.
    pods_made: u32,
    pub(crate) requests: Vec<String>,
    /// Parsed JSON bodies of `POST /v2/pods` requests, oldest first.
    pub(crate) create_bodies: Vec<serde_json::Value>,
}

pub(crate) const NO_PODS: &str =
    r#"{"pods":[],"pagination":{"hasNextPage":false,"nextCursor":null}}"#;

pub(crate) const POD_WITH_PRICE: &str =
    r#"{"id":"pod-1","name":"n","status":"PROVISIONING","cost":0.22}"#;
pub(crate) const POD_WITHOUT_PRICE: &str = r#"{"id":"pod-1","name":"n","status":"PROVISIONING"}"#;

/// A `GET /v2/pods` page of `(id, name)` pods, each billing 0.25 per hour.
pub(crate) fn pod_page(pods: &[(String, String)]) -> String {
    let pods: Vec<String> = pods
        .iter()
        .map(|(id, name)| {
            format!(r#"{{"id":"{id}","name":"{name}","status":"RUNNING","cost":0.25}}"#)
        })
        .collect();
    format!(
        r#"{{"pods":[{}],"pagination":{{"hasNextPage":false,"nextCursor":null}}}}"#,
        pods.join(",")
    )
}

pub(crate) struct Mock {
    pub(crate) base: String,
    pub(crate) state: Arc<Mutex<MockState>>,
}

impl Mock {
    /// A mock with a 10 USD balance, a quiet account, a catalog pricing the 3090 at 0.22 per hour in both clouds,
    /// and creates that answer with a priced pod.
    pub(crate) fn start() -> Mock {
        let state = Arc::new(Mutex::new(MockState {
            balance: Some(10.0),
            billing_mode: Some("PREPAID".to_string()),
            spend_rate: 0.0,
            spend_rate_limit: 80.0,
            create: (201, POD_WITH_PRICE.to_string()),
            next_creates: VecDeque::new(),
            next_create_replies: VecDeque::new(),
            on_create: None,
            next_balances: VecDeque::new(),
            next_limits: VecDeque::new(),
            next_catalogs: VecDeque::new(),
            next_lists: VecDeque::new(),
            next_gets: VecDeque::new(),
            catalog_lists_gpu: true,
            extra_gpus: Vec::new(),
            gpu_price: 0.22,
            drop_create: false,
            pods: NO_PODS.to_string(),
            rented: None,
            booting_reads: 0,
            fail_deletes: 0,
            list_fails: false,
            on_balance: None,
            on_limits: None,
            pods_made: 0,
            requests: Vec::new(),
            create_bodies: Vec::new(),
        }));
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind the mock");
        let base = format!("http://{}/v2", listener.local_addr().unwrap());
        let served = Arc::clone(&state);
        thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { return };
                let mut buf = Vec::new();
                let mut chunk = [0u8; 4096];
                let head_end = loop {
                    let n = stream.read(&mut chunk).unwrap_or(0);
                    if n == 0 {
                        break None;
                    }
                    buf.extend_from_slice(&chunk[..n]);
                    if let Some(at) = String::from_utf8_lossy(&buf).find("\r\n\r\n") {
                        break Some(at + 4);
                    }
                };
                let Some(head_end) = head_end else { continue };
                let head = String::from_utf8_lossy(&buf[..head_end]).into_owned();
                let length = head
                    .lines()
                    .find_map(|l| {
                        let (k, v) = l.split_once(':')?;
                        k.eq_ignore_ascii_case("content-length")
                            .then(|| v.trim().parse::<usize>().ok())
                            .flatten()
                    })
                    .unwrap_or(0);
                while buf.len() < head_end + length {
                    let n = stream.read(&mut chunk).unwrap_or(0);
                    if n == 0 {
                        break;
                    }
                    buf.extend_from_slice(&chunk[..n]);
                }
                let mut line = head.lines().next().unwrap_or_default().split(' ');
                let (method, path) = (line.next().unwrap_or(""), line.next().unwrap_or(""));
                let mut state = served.lock().unwrap();
                state.requests.push(format!("{method} {path}"));
                let reply = match (method, path) {
                    ("GET", "/v2/billing/balance") => {
                        if let Some(queued) = state.next_balances.pop_front() {
                            queued
                        } else {
                            let balance = match &mut state.on_balance {
                                Some(hook) => hook(),
                                None => state.balance,
                            };
                            match balance {
                                Some(amount) => {
                                    let body = match &state.billing_mode {
                                        Some(mode) => format!(
                                            r#"{{"balanceAmount":{amount},"billingMode":{mode:?}}}"#
                                        ),
                                        None => format!(r#"{{"balanceAmount":{amount}}}"#),
                                    };
                                    MockReply::json(200, body)
                                }
                                None => MockReply::json(
                                    503,
                                    r#"{"title":"Unavailable","status":503,"detail":"down"}"#,
                                ),
                            }
                        }
                    }
                    ("GET", "/v2/account/limits") => {
                        if let Some(hook) = &mut state.on_limits {
                            hook();
                        }
                        if let Some(queued) = state.next_limits.pop_front() {
                            queued
                        } else {
                            MockReply::json(
                                200,
                                format!(
                                    r#"{{"serverlessWorkers":{{"limit":10}},"spendRate":{{"current":{},"limit":{}}}}}"#,
                                    state.spend_rate, state.spend_rate_limit
                                ),
                            )
                        }
                    }
                    ("GET", "/v2/catalog/gpus") => {
                        if let Some(queued) = state.next_catalogs.pop_front() {
                            queued
                        } else {
                            let price = state.gpu_price;
                            let mut entries = Vec::new();
                            if state.catalog_lists_gpu {
                                entries.push(format!(
                                    r#"{{"id":"NVIDIA GeForce RTX 3090","name":"RTX 3090","secure":true,"community":true,"price":{{"community":{price},"secure":{price}}}}}"#
                                ));
                            }
                            entries.extend(state.extra_gpus.iter().cloned());
                            MockReply::json(200, format!(r#"{{"gpus":[{}]}}"#, entries.join(",")))
                        }
                    }
                    ("POST", "/v2/pods") => {
                        let asked: serde_json::Value =
                            serde_json::from_slice(&buf[head_end..]).unwrap_or_default();
                        state.create_bodies.push(asked.clone());
                        let mut reply = state
                            .on_create
                            .as_mut()
                            .and_then(|hook| hook(&asked))
                            .or_else(|| state.next_create_replies.pop_front())
                            .unwrap_or_else(|| {
                                let (status, body) = state
                                    .next_creates
                                    .pop_front()
                                    .unwrap_or_else(|| state.create.clone());
                                MockReply::json(status, body)
                            });
                        let id = format!("pod-{}", state.pods_made + 1);
                        if state.rented.is_some() {
                            let name = asked["name"].as_str().unwrap_or_default().to_string();
                            if reply.status == 201 {
                                reply.body = format!(
                                    r#"{{"id":"{id}","name":"{name}","status":"PROVISIONING","cost":{}}}"#,
                                    state.gpu_price
                                );
                            }
                            state.pods_made += 1;
                            state.rented.iter_mut().for_each(|rented| {
                                rented.push((id.clone(), name.clone()));
                            });
                        } else if reply.status == 201 && reply.body == POD_WITH_PRICE {
                            state.pods_made += 1;
                            reply.body = format!(
                                r#"{{"id":"{id}","name":"n","status":"PROVISIONING","cost":{}}}"#,
                                state.gpu_price
                            );
                        }
                        if state.drop_create {
                            continue;
                        }
                        reply
                    }
                    ("GET", "/v2/pods") if !state.next_lists.is_empty() => {
                        state.next_lists.pop_front().unwrap()
                    }
                    ("GET", "/v2/pods") if state.list_fails => MockReply::json(
                        503,
                        r#"{"title":"Unavailable","status":503,"detail":"down"}"#,
                    ),
                    ("GET", "/v2/pods") => MockReply::json(
                        200,
                        state
                            .rented
                            .as_ref()
                            .map_or_else(|| state.pods.clone(), |rented| pod_page(rented)),
                    ),
                    ("GET", p) if p.starts_with("/v2/pods/") => {
                        if let Some(queued) = state.next_gets.pop_front() {
                            queued
                        } else {
                            let id = p.trim_start_matches("/v2/pods/");
                            let known = state
                                .rented
                                .iter()
                                .flatten()
                                .any(|(rented, _)| rented == id);
                            if known && state.booting_reads > 0 {
                                state.booting_reads -= 1;
                                MockReply::json(
                                    200,
                                    format!(r#"{{"id":"{id}","status":"RUNNING","cost":0.22}}"#),
                                )
                            } else if known {
                                MockReply::json(
                                    200,
                                    format!(
                                        r#"{{"id":"{id}","status":"RUNNING","cost":0.22,"ssh":{{"direct":{{"host":"1.2.3.4","port":40001}}}}}}"#
                                    ),
                                )
                            } else {
                                MockReply::json(
                                    404,
                                    r#"{"title":"Not Found","status":404,"detail":"x"}"#,
                                )
                            }
                        }
                    }
                    ("DELETE", p) if p.starts_with("/v2/pods/") => {
                        if state.fail_deletes > 0 {
                            state.fail_deletes -= 1;
                            MockReply::json(
                                500,
                                r#"{"title":"Internal","status":500,"detail":"delete refused"}"#,
                            )
                        } else {
                            let id = p.trim_start_matches("/v2/pods/");
                            if let Some(rented) = &mut state.rented {
                                rented.retain(|(rented, _)| rented != id);
                            }
                            MockReply::json(204, String::new())
                        }
                    }
                    _ => MockReply::json(404, r#"{"title":"Not Found","status":404,"detail":"x"}"#),
                };
                drop(state);
                let mut extra_headers = String::new();
                for (name, value) in &reply.headers {
                    extra_headers.push_str(&format!("{name}: {value}\r\n"));
                }
                let wire = format!(
                    "HTTP/1.1 {} X\r\nContent-Type: application/json\r\n{extra_headers}Content-Length: {}\r\nConnection: close\r\n\r\n{}",
                    reply.status,
                    reply.body.len(),
                    reply.body
                );
                let _ = stream.write_all(wire.as_bytes());
            }
        });
        Mock { base, state }
    }

    /// The recorded requests, oldest first.
    pub(crate) fn requests(&self) -> Vec<String> {
        self.state.lock().unwrap().requests.clone()
    }

    /// How many recorded requests equal `request`.
    pub(crate) fn count(&self, request: &str) -> usize {
        self.requests().iter().filter(|r| *r == request).count()
    }

    /// The pods the mock has rented and not deleted.
    pub(crate) fn rented(&self) -> Vec<(String, String)> {
        self.state
            .lock()
            .unwrap()
            .rented
            .clone()
            .unwrap_or_default()
    }
}
