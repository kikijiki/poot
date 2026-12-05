//! A Runpod REST v2 contract mock: a loopback server that routes by method and path and answers the shapes the
//! v2 documents (`/billing/balance`, `/account/limits`, `/catalog/gpus`, `/pods`), so the guard is tested through
//! the real client over real HTTP. Every request is recorded as `"<METHOD> <path>"`.

use std::collections::VecDeque;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};
use std::thread;

/// What the mock answers with. Tests change it between calls.
pub(crate) struct MockState {
    /// `None` answers the balance read with a 503.
    pub(crate) balance: Option<f64>,
    pub(crate) spend_rate: f64,
    /// `(status, body)` of `POST /v2/pods`.
    pub(crate) create: (u16, String),
    /// Answers for the next creates, before `create`.
    pub(crate) next_creates: VecDeque<(u16, String)>,
    /// Whether the GPU catalog lists `NVIDIA GeForce RTX 3090`.
    pub(crate) catalog_lists_gpu: bool,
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
    /// `true` answers `GET /v2/pods` with a 503.
    pub(crate) list_fails: bool,
    /// Run while `GET /v2/billing/balance` is served: overrides `balance` so a test can model late-posting steps.
    pub(crate) on_balance: Option<Box<dyn FnMut() -> Option<f64> + Send>>,
    /// Run while `GET /v2/account/limits` is served: a test moves its clock here to make that read slow.
    pub(crate) on_limits: Option<Box<dyn FnMut() + Send>>,
    /// How many creates have made a pod: pod ids are `pod-1`, `pod-2`, and so on, never reused.
    pods_made: u32,
    pub(crate) requests: Vec<String>,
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
            spend_rate: 0.0,
            create: (201, POD_WITH_PRICE.to_string()),
            next_creates: VecDeque::new(),
            catalog_lists_gpu: true,
            gpu_price: 0.22,
            drop_create: false,
            pods: NO_PODS.to_string(),
            rented: None,
            booting_reads: 0,
            list_fails: false,
            on_balance: None,
            on_limits: None,
            pods_made: 0,
            requests: Vec::new(),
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
                let (status, body) = match (method, path) {
                    ("GET", "/v2/billing/balance") => {
                        let balance = match &mut state.on_balance {
                            Some(hook) => hook(),
                            None => state.balance,
                        };
                        match balance {
                            Some(amount) => (
                                200,
                                format!(r#"{{"balanceAmount":{amount},"billingMode":"PREPAID"}}"#),
                            ),
                            None => (
                                503,
                                r#"{"title":"Unavailable","status":503,"detail":"down"}"#.into(),
                            ),
                        }
                    }
                    ("GET", "/v2/account/limits") => {
                        if let Some(hook) = &mut state.on_limits {
                            hook();
                        }
                        (
                            200,
                            format!(
                                r#"{{"serverlessWorkers":{{"limit":10}},"spendRate":{{"current":{},"limit":80}}}}"#,
                                state.spend_rate
                            ),
                        )
                    }
                    ("GET", "/v2/catalog/gpus") => {
                        let price = state.gpu_price;
                        let gpus = if state.catalog_lists_gpu {
                            format!(
                                r#"{{"id":"NVIDIA GeForce RTX 3090","name":"RTX 3090","secure":true,"community":true,"price":{{"community":{price},"secure":{price}}}}}"#
                            )
                        } else {
                            String::new()
                        };
                        (200, format!(r#"{{"gpus":[{gpus}]}}"#))
                    }
                    ("POST", "/v2/pods") => {
                        let asked: serde_json::Value =
                            serde_json::from_slice(&buf[head_end..]).unwrap_or_default();
                        let (status, mut body) = state
                            .next_creates
                            .pop_front()
                            .unwrap_or_else(|| state.create.clone());
                        let id = format!("pod-{}", state.pods_made + 1);
                        if state.rented.is_some() {
                            let name = asked["name"].as_str().unwrap_or_default().to_string();
                            if status == 201 {
                                body = format!(
                                    r#"{{"id":"{id}","name":"{name}","status":"PROVISIONING","cost":{}}}"#,
                                    state.gpu_price
                                );
                            }
                            state.pods_made += 1;
                            state.rented.iter_mut().for_each(|rented| {
                                rented.push((id.clone(), name.clone()));
                            });
                        } else if status == 201 && body == POD_WITH_PRICE {
                            state.pods_made += 1;
                            body = format!(
                                r#"{{"id":"{id}","name":"n","status":"PROVISIONING","cost":{}}}"#,
                                state.gpu_price
                            );
                        }
                        if state.drop_create {
                            continue;
                        }
                        (status, body)
                    }
                    ("GET", "/v2/pods") if state.list_fails => (
                        503,
                        r#"{"title":"Unavailable","status":503,"detail":"down"}"#.into(),
                    ),
                    ("GET", "/v2/pods") => (
                        200,
                        state
                            .rented
                            .as_ref()
                            .map_or_else(|| state.pods.clone(), |rented| pod_page(rented)),
                    ),
                    ("GET", p) if p.starts_with("/v2/pods/") => {
                        let id = p.trim_start_matches("/v2/pods/");
                        let known = state
                            .rented
                            .iter()
                            .flatten()
                            .any(|(rented, _)| rented == id);
                        if known && state.booting_reads > 0 {
                            state.booting_reads -= 1;
                            (
                                200,
                                format!(r#"{{"id":"{id}","status":"RUNNING","cost":0.22}}"#),
                            )
                        } else if known {
                            (
                                200,
                                format!(
                                    r#"{{"id":"{id}","status":"RUNNING","cost":0.22,"ssh":{{"direct":{{"host":"1.2.3.4","port":40001}}}}}}"#
                                ),
                            )
                        } else {
                            (
                                404,
                                r#"{"title":"Not Found","status":404,"detail":"x"}"#.into(),
                            )
                        }
                    }
                    ("DELETE", p) if p.starts_with("/v2/pods/") => {
                        let id = p.trim_start_matches("/v2/pods/");
                        if let Some(rented) = &mut state.rented {
                            rented.retain(|(rented, _)| rented != id);
                        }
                        (204, String::new())
                    }
                    _ => (
                        404,
                        r#"{"title":"Not Found","status":404,"detail":"x"}"#.into(),
                    ),
                };
                drop(state);
                let reply = format!(
                    "HTTP/1.1 {status} X\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(reply.as_bytes());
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
