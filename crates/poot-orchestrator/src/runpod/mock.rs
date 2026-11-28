//! A Runpod REST v2 contract mock: a loopback server that routes by method and path and answers the shapes the
//! v2 documents (`/billing/balance`, `/account/limits`, `/catalog/gpus`, `/pods`), so the guard is tested through
//! the real client over real HTTP. Every request is recorded as `"<METHOD> <path>"`.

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
    /// Whether the GPU catalog lists `NVIDIA GeForce RTX 3090`.
    pub(crate) catalog_lists_gpu: bool,
    /// `true` closes the connection on `POST /v2/pods` without answering: a create whose outcome is unknown.
    pub(crate) drop_create: bool,
    /// The body of `GET /v2/pods`.
    pub(crate) pods: String,
    pub(crate) requests: Vec<String>,
}

pub(crate) const NO_PODS: &str =
    r#"{"pods":[],"pagination":{"hasNextPage":false,"nextCursor":null}}"#;

pub(crate) const POD_WITH_PRICE: &str =
    r#"{"id":"pod-1","name":"n","status":"PROVISIONING","cost":0.22}"#;
pub(crate) const POD_WITHOUT_PRICE: &str = r#"{"id":"pod-1","name":"n","status":"PROVISIONING"}"#;

pub(crate) struct Mock {
    pub(crate) base: String,
    pub(crate) state: Arc<Mutex<MockState>>,
}

impl Mock {
    /// A mock with a 10 USD balance, a quiet account, a catalog pricing the 3090 at 0.22 per hour in both clouds,
    /// and creates that answer with a priced pod. Each created pod gets the next id.
    pub(crate) fn start() -> Mock {
        let state = Arc::new(Mutex::new(MockState {
            balance: Some(10.0),
            spend_rate: 0.0,
            create: (201, POD_WITH_PRICE.to_string()),
            catalog_lists_gpu: true,
            drop_create: false,
            pods: NO_PODS.to_string(),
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
                    ("GET", "/v2/billing/balance") => match state.balance {
                        Some(amount) => (
                            200,
                            format!(r#"{{"balanceAmount":{amount},"billingMode":"PREPAID"}}"#),
                        ),
                        None => (
                            503,
                            r#"{"title":"Unavailable","status":503,"detail":"down"}"#.into(),
                        ),
                    },
                    ("GET", "/v2/account/limits") => (
                        200,
                        format!(
                            r#"{{"serverlessWorkers":{{"limit":10}},"spendRate":{{"current":{},"limit":80}}}}"#,
                            state.spend_rate
                        ),
                    ),
                    ("GET", "/v2/catalog/gpus") => {
                        let gpus = if state.catalog_lists_gpu {
                            r#"{"id":"NVIDIA GeForce RTX 3090","name":"RTX 3090","secure":true,"community":true,"price":{"community":0.22,"secure":0.22}}"#
                        } else {
                            ""
                        };
                        (200, format!(r#"{{"gpus":[{gpus}]}}"#))
                    }
                    ("POST", "/v2/pods") if state.drop_create => continue,
                    ("POST", "/v2/pods") => state.create.clone(),
                    ("GET", "/v2/pods") => (200, state.pods.clone()),
                    ("DELETE", p) if p.starts_with("/v2/pods/") => (204, String::new()),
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
}
