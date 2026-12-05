//! POOT-1711: `poot-serve --wide-device vpu` over the Intel NPU and the Intel Arc iGPU on Qwen2.5-0.5B-Instruct
//! (its F16 GGUF): the server opens the split and answers requests with the all-iGPU server's tokens.
//!
//! Both servers are the production binary with the same flags but for the split's, the all-iGPU one first, one at
//! a time. Each prompt is longer than a piece of 128, so the NPU runs a piece of 128 and a padded one of 64, and
//! the iGPU the prompt's last token, which picks the first token, and every decode step. The requests go through
//! four of the server's five sampling heads: greedy, greedy with logprobs, a seeded nucleus draw, and a seeded
//! draw with presence and frequency penalties, whose history the host writes into a home both devices share.
//! Both serve the default four rows; over widths 64 and 128 no bucket of four rows times a width is declared, so
//! the NPU runs one-row steps alone.
//!
//! **How answers are compared.** Exactly: each completion's text, finish reason and token counts, and where the
//! request asks logprobs, its token strings. The tiers do not promise that (ADR-0101, ADR-0114): the iGPU picks
//! from logits over KV the NPU computed in FP16, which is tier 2, so a pick can differ where two candidates lie
//! closer than that error moves them. A seeded draw is held the same way: its noise is exact and the same on
//! both servers (the same seed and column, tier 1), so it differs only where the logits would have flipped it.
//! The requests are pinned and both devices are deterministic, so the row gives one answer every run; it prints
//! the all-iGPU server's margin between its two largest logprobs at each greedy pick.
//!
//! ```text
//! POOT_MODELS_DIR=$HOME/models nix develop .#npu-intel -c cargo nextest run -p poot-serve --features poot-serve/vpu --test served_npu_split_hardware --test-threads=1 --no-capture
//! ```

#![cfg(feature = "vpu")]

use std::fs::File;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use poot_llm::driver::{BackendChoice, open_executor};
use poot_runtime_common::DeviceBackend;
use poot_runtime_common::device_skip::open_or_skip;
use poot_test_util::contained_child::ContainChild;
use serde_json::{Value, json};

/// A server compiles every entry before it listens, the NPU's vendor compiles among them.
const STARTUP_TIMEOUT: Duration = Duration::from_secs(20 * 60);
const REQUEST_TIMEOUT: Duration = Duration::from_secs(600);
/// Positions per sequence: a prompt of up to 224 tokens and the tokens generated after it.
const MAX_SEQ: usize = 256;
const NEW: usize = 32;

fn prose() -> String {
    "Chapter 1. The harbour town woke slowly under a grey sky. Fishermen mended their nets beside the stone \
     quay, while a baker carried warm loaves to the inn. Nobody expected the old lighthouse keeper to return \
     after so many years, yet there she was, walking up the hill with a battered suitcase and a letter that \
     would change the town's history. Chapter 2. The harbour town woke slowly under a grey sky. Fishermen \
     mended their nets beside the stone quay, while a baker carried warm loaves to the inn. Nobody expected \
     the old lighthouse keeper to return after so many years, yet there she was, walking up the hill with a \
     battered suitcase and a letter that would change the town's history. Chapter 3. The harbour town woke \
     slowly under a grey sky. Fishermen"
        .to_string()
}

fn count() -> String {
    (1..50).map(|i| format!("{i}, ")).collect()
}

/// The requests, by name.
fn requests() -> Vec<(&'static str, Value)> {
    vec![
        (
            "greedy over prose",
            json!({"prompt": prose(), "max_tokens": NEW, "temperature": 0}),
        ),
        (
            "greedy over a count",
            json!({"prompt": count(), "max_tokens": NEW, "temperature": 0}),
        ),
        (
            "greedy with logprobs",
            json!({"prompt": prose(), "max_tokens": NEW, "temperature": 0, "logprobs": 2}),
        ),
        (
            "seeded nucleus draw",
            json!({"prompt": prose(), "max_tokens": NEW, "temperature": 0.8, "top_p": 0.95, "seed": 7}),
        ),
        (
            "seeded draw with penalties",
            json!({
                "prompt": count(), "max_tokens": NEW, "temperature": 0.7, "seed": 11,
                "presence_penalty": 0.4, "frequency_penalty": 0.4
            }),
        ),
    ]
}

/// The checkpoint, or `None` (a printed SKIP) without it.
fn checkpoint() -> Option<PathBuf> {
    poot_test_util::model_path(poot_test_util::checkpoint!(
        "qwen2.5-0.5b-gguf/qwen2.5-0.5b-instruct-fp16.gguf"
    ))
}

/// Hold `/tmp/poot-vpu.lock` until the returned file drops: two runs never share the NPU.
fn npu_lock() -> File {
    let lock = File::options()
        .create(true)
        .truncate(false)
        .write(true)
        .open("/tmp/poot-vpu.lock")
        .expect("open the NPU lock file");
    lock.lock().expect("take the NPU lock");
    lock
}

/// A directory removed when dropped.
struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn unused_loopback_addr() -> SocketAddr {
    TcpListener::bind("127.0.0.1:0")
        .expect("reserve a loopback port")
        .local_addr()
        .expect("its address")
}

fn spawn_reader<R: Read + Send + 'static>(
    mut reader: R,
    log: Arc<Mutex<Vec<u8>>>,
) -> JoinHandle<()> {
    std::thread::spawn(move || {
        let mut bytes = [0u8; 4096];
        loop {
            match reader.read(&mut bytes) {
                Ok(0) | Err(_) => return,
                Ok(len) => log
                    .lock()
                    .expect("the log")
                    .extend_from_slice(&bytes[..len]),
            }
        }
    })
}

/// The production binary, serving.
struct Server {
    child: Child,
    addr: SocketAddr,
    log: Arc<Mutex<Vec<u8>>>,
    readers: Vec<JoinHandle<()>>,
}

impl Server {
    /// Start the binary on `model` with `split`'s flags beside the common ones, and wait until it serves; its
    /// whole log if it exits or does not serve in time.
    fn start(model: &Path, split: &[&str]) -> Result<Self, String> {
        // Read at runtime: a compile cache could serve another checkout's path baked in with `env!`.
        let binary = std::env::var("CARGO_BIN_EXE_poot-serve")
            .expect("CARGO_BIN_EXE_poot-serve must be set by cargo for test binaries");
        let addr = unused_loopback_addr();
        let mut child = Command::new(binary)
            .contained()
            .arg(model)
            .arg(addr.to_string())
            .args(["--backend", "wgpu"])
            .args(["--max-seq", &MAX_SEQ.to_string()])
            .args([
                "--request-timeout-secs",
                "600",
                "--write-timeout-secs",
                "600",
            ])
            .args(split)
            .env("RUST_LOG", "info")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn poot-serve");
        let log = Arc::new(Mutex::new(Vec::new()));
        let readers = vec![
            spawn_reader(child.stdout.take().expect("stdout"), Arc::clone(&log)),
            spawn_reader(child.stderr.take().expect("stderr"), Arc::clone(&log)),
        ];
        let mut server = Self {
            child,
            addr,
            log,
            readers,
        };
        let deadline = Instant::now() + STARTUP_TIMEOUT;
        loop {
            if let Some(status) = server.child.try_wait().expect("poll the server") {
                return Err(format!(
                    "exited during startup ({status}):\n{}",
                    server.log()
                ));
            }
            if exchange(addr, "GET", "/health", "", Duration::from_secs(2))
                .is_ok_and(|(status, _)| status == 200)
            {
                return Ok(server);
            }
            if Instant::now() > deadline {
                return Err(format!(
                    "did not serve in {STARTUP_TIMEOUT:?}:\n{}",
                    server.log()
                ));
            }
            std::thread::sleep(Duration::from_millis(200));
        }
    }

    fn log(&self) -> String {
        String::from_utf8_lossy(&self.log.lock().expect("the log")).into_owned()
    }

    /// The answer to the completion `request`.
    fn complete(&self, request: &Value) -> Value {
        let (status, body) = exchange(
            self.addr,
            "POST",
            "/v1/completions",
            &request.to_string(),
            REQUEST_TIMEOUT,
        )
        .unwrap_or_else(|error| panic!("the request fails: {error}\n{}", self.log()));
        assert_eq!(status, 200, "{body}\n{}", self.log());
        serde_json::from_str(&body).expect("a JSON answer")
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        for reader in self.readers.drain(..) {
            let _ = reader.join();
        }
    }
}

/// One HTTP exchange on its own connection: the status code and the body.
fn exchange(
    addr: SocketAddr,
    method: &str,
    path: &str,
    body: &str,
    timeout: Duration,
) -> std::io::Result<(u16, String)> {
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_secs(2))?;
    stream.set_read_timeout(Some(timeout))?;
    stream.set_write_timeout(Some(timeout))?;
    write!(
        stream,
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: \
         {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )?;
    let mut response = String::new();
    stream.read_to_string(&mut response)?;
    let malformed = || std::io::Error::other(format!("a malformed response: {response:?}"));
    let (head, body) = response.split_once("\r\n\r\n").ok_or_else(malformed)?;
    let status = head
        .split(' ')
        .nth(1)
        .and_then(|code| code.parse().ok())
        .ok_or_else(malformed)?;
    Ok((status, body.to_string()))
}

/// What of an answer two servers must give alike.
fn compared(answer: &Value) -> Value {
    let choice = &answer["choices"][0];
    json!({
        "text": choice["text"],
        "finish_reason": choice["finish_reason"],
        "tokens": choice["logprobs"]["tokens"],
        "usage": answer["usage"],
    })
}

/// The margin between the two largest logprobs at each pick of an answer that records them.
fn margins(answer: &Value) -> Vec<f64> {
    let Some(picks) = answer["choices"][0]["logprobs"]["top_logprobs"].as_array() else {
        return Vec::new();
    };
    picks
        .iter()
        .filter_map(|top| {
            let mut values: Vec<f64> = top
                .as_object()?
                .values()
                .filter_map(Value::as_f64)
                .collect();
            values.sort_by(|a, b| b.total_cmp(a));
            Some(values.first()? - values.get(1)?)
        })
        .collect()
}

/// The server opens a width split over the Intel NPU and the iGPU and answers each request as the all-iGPU
/// server does.
///
/// Mutations, each red: prepare the asked head on the wide device (`Driver::entry_head` returns `head`): the
/// split server exits at startup on the NPU's refusal of the draw. Lower `RedOp::Sum` as `ReduceMax` in the
/// NPU's `opset_op`: the KV the NPU writes is wrong and the answers differ.
#[test]
fn a_server_split_over_the_intel_npu_answers_as_the_all_igpu_server() {
    let Some(model) = checkpoint() else {
        return;
    };
    let _lock = npu_lock();
    let Some(wgpu) = open_or_skip(DeviceBackend::Wgpu, open_executor(BackendChoice::Wgpu)) else {
        return;
    };
    drop(wgpu);
    let Some(npu) = open_or_skip(DeviceBackend::IntelNpu, open_executor(BackendChoice::Vpu)) else {
        return;
    };
    drop(npu);
    let requests = requests();
    let whole = Server::start(&model, &[]).expect("the all-iGPU server starts");
    let reference: Vec<Value> = requests
        .iter()
        .map(|(_, request)| whole.complete(request))
        .collect();
    drop(whole);
    for ((name, _), answer) in requests.iter().zip(&reference) {
        let prompt = answer["usage"]["prompt_tokens"]
            .as_u64()
            .expect("a prompt token count");
        assert!(
            prompt > 129 && prompt as usize + NEW <= MAX_SEQ,
            "{name}: a prompt of {prompt} tokens"
        );
        println!(
            "RECEIPT all-iGPU, {name} ({prompt} prompt tokens): {} margins {:.3?}",
            compared(answer),
            margins(answer)
        );
    }

    let cache =
        Scratch(std::env::temp_dir().join(format!("poot-serve-npu-split-{}", std::process::id())));
    let cache_flag = cache.0.to_str().expect("a UTF-8 temporary directory");
    let flags = [
        "--wide-device",
        "vpu",
        "--wide-from",
        "2",
        "--wide-step-widths",
        "64,128",
        "--wide-blob-cache",
        cache_flag,
    ];
    let began = Instant::now();
    let split = Server::start(&model, &flags).expect("the split server starts");
    println!("RECEIPT the split served after {:?}", began.elapsed());
    for line in split
        .log()
        .lines()
        .filter(|line| line.contains("engine plan") || line.contains("width split"))
    {
        println!("RECEIPT {line}");
    }
    let mut differing = Vec::new();
    for ((name, request), want) in requests.iter().zip(&reference) {
        let asked = Instant::now();
        let got = split.complete(request);
        println!(
            "RECEIPT split, {name}, answered in {:?}: {}",
            asked.elapsed(),
            compared(&got)
        );
        if compared(&got) != compared(want) {
            differing.push(format!(
                "{name}: the split answered {}, the all-iGPU server {}",
                compared(&got),
                compared(want)
            ));
        }
    }
    assert!(differing.is_empty(), "{}", differing.join("\n"));
}
