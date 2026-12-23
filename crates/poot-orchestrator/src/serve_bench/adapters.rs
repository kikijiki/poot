//! Persistent inference server lifecycle adapters (`poot-serve`, `llama-server`, `vllm serve`).
//!
//! Binds a free loopback port, launches the server in its own process group (`process_group(0)`),
//! polls `GET /health` until HTTP 200 (or early child exit), verifies build/version/backend provenance
//! and slot capacity, and terminates the entire process group cleanly (`SIGTERM` -> `SIGKILL`) on drop.

use std::fs::File;
use std::net::TcpListener;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::Duration;

use serde::{Deserialize, Serialize};

use super::observer::parse_gguf_shard_name;
use super::{ServeBenchError, ServeBenchResult};
use crate::clock::Clock;

/// Margin tokens added above `max_prompt_tokens + output_tokens` for BOS, chat template markers,
/// subword variance on punctuation-dense code blocks, and last-token slot.
pub(crate) const SERVER_MARGIN_TOKENS: u32 = 512;

const DEFAULT_HEALTH_TIMEOUT: Duration = Duration::from_secs(1800);

/// Supported serving engines.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum ServeFramework {
    Poot,
    Llamacpp,
    Vllm,
}

impl ServeFramework {
    pub(crate) fn parse(raw: &str) -> ServeBenchResult<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "poot" | "poot-serve" => Ok(Self::Poot),
            "llamacpp" | "llama.cpp" | "llama-server" => Ok(Self::Llamacpp),
            "vllm" => Ok(Self::Vllm),
            other => Err(ServeBenchError::UnsupportedFramework {
                framework: other.to_string(),
            }),
        }
    }

    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Poot => "poot",
            Self::Llamacpp => "llamacpp",
            Self::Vllm => "vllm",
        }
    }

    pub(crate) fn default_binary(self) -> String {
        match self {
            Self::Poot => std::env::var("POOT_SERVE_BIN").unwrap_or_else(|_| "poot-serve".into()),
            Self::Llamacpp => {
                std::env::var("LLAMA_SERVER_BIN").unwrap_or_else(|_| "llama-server".into())
            }
            Self::Vllm => {
                std::env::var("VLLM_PYTHON").unwrap_or_else(|_| "/opt/venvs/vllm/bin/python".into())
            }
        }
    }
}

/// Configuration for launching one persistent inference server instance.
#[derive(Debug, Clone)]
pub(crate) struct ServerLaunchSpec {
    pub(crate) framework: ServeFramework,
    pub(crate) server_bin: String,
    pub(crate) model_path: PathBuf,
    pub(crate) precision: String,
    pub(crate) backend: String,
    pub(crate) concurrency: u32,
    pub(crate) max_prompt_tokens: u32,
    pub(crate) output_tokens: u32,
    pub(crate) gpu_mem_util: f64,
    pub(crate) override_tensor: Option<String>,
    pub(crate) health_timeout: Option<Duration>,
}

impl ServerLaunchSpec {
    pub(crate) fn max_seq(&self) -> u32 {
        self.max_prompt_tokens
            .saturating_add(self.output_tokens)
            .saturating_add(SERVER_MARGIN_TOKENS)
    }
}

/// Provenance and capacity metadata queried from a healthy server.
#[derive(Debug, Clone)]
pub(crate) struct ServerMetadata {
    pub(crate) model_api_id: String,
    pub(crate) server_slots: u32,
    pub(crate) precision: String,
    pub(crate) backend: String,
    pub(crate) framework_version: Option<String>,
    /// Full `/v1/identity` object when `framework == ServeFramework::Poot`.
    pub(crate) poot_identity: Option<serde_json::Map<String, serde_json::Value>>,
    pub(crate) caveats: Vec<String>,
}

/// Allocate an ephemeral loopback TCP port.
pub(crate) fn allocate_free_loopback_port() -> ServeBenchResult<u16> {
    let listener = TcpListener::bind("127.0.0.1:0").map_err(ServeBenchError::BindLoopbackPort)?;
    let port = listener.local_addr()?.port();
    drop(listener);
    Ok(port)
}

fn vllm_dtype(precision: &str) -> &'static str {
    match precision.to_ascii_lowercase().as_str() {
        "bf16" => "bfloat16",
        "fp16" | "f16" => "float16",
        "f32" => "float32",
        _ => "auto",
    }
}

fn vllm_quantization(precision: &str) -> Option<&'static str> {
    match precision.to_ascii_lowercase().as_str() {
        "gptq-int4" => Some("gptq"),
        "awq-int4" => Some("awq"),
        "mxfp4" => Some("mxfp4"),
        _ => None,
    }
}

/// Resolve `model_path` to the `.gguf` file `llama-server` loads (a direct `.gguf` file, single `.gguf` inside
/// a directory, the `-00001-of-0000M.gguf` shard of a split set, or on-demand HF->GGUF conversion when available).
pub(crate) fn resolve_gguf_for_llamacpp(
    model_path: &Path,
    precision: &str,
) -> ServeBenchResult<PathBuf> {
    if !model_path.is_dir() {
        if model_path.is_file() {
            return Ok(model_path.to_path_buf());
        }
        return Err(ServeBenchError::MissingGgufPath {
            path: model_path.to_path_buf(),
        });
    }

    let mut ggufs: Vec<PathBuf> = std::fs::read_dir(model_path)?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|s| s.to_str())
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
        })
        .collect();
    ggufs.sort();

    if ggufs.len() == 1 {
        return Ok(ggufs.remove(0));
    }

    // Check for a complete split shard set `<stem>-00001-of-0000M.gguf`.
    if !ggufs.is_empty()
        && let Some((first_stem, total)) = parse_gguf_shard_name(&ggufs[0])
        && ggufs.len() == total
    {
        let first_name = format!("{first_stem}-00001-of-{total:05}.gguf");
        if let Some(first) = ggufs
            .iter()
            .find(|p| p.file_name().and_then(|s| s.to_str()) == Some(first_name.as_str()))
        {
            return Ok(first.clone());
        }
    }

    if !ggufs.is_empty() {
        let want = precision.to_ascii_lowercase();
        let matches: Vec<PathBuf> = ggufs
            .iter()
            .filter(|p| {
                p.file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|n| n.to_ascii_lowercase().contains(&want))
            })
            .cloned()
            .collect();
        if matches.len() == 1 {
            return Ok(matches[0].clone());
        }
        // Also check first shards among matching precision stems.
        let shard1_matches: Vec<PathBuf> = matches
            .into_iter()
            .filter(|p| {
                p.file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|n| n.contains("-00001-of-"))
            })
            .collect();
        if shard1_matches.len() == 1 {
            return Ok(shard1_matches[0].clone());
        }
        return Err(ServeBenchError::AmbiguousGgufPrecision {
            dir: model_path.to_path_buf(),
            precision: precision.to_string(),
        });
    }

    // On-demand HF -> GGUF conversion when running inside the bench container image.
    convert_hf_dir_to_gguf(model_path, precision)
}

fn convert_hf_dir_to_gguf(hf_dir: &Path, precision: &str) -> ServeBenchResult<PathBuf> {
    let p = precision.to_ascii_lowercase();
    let (outtype, kquant) = if p == "f16" || p == "fp16" {
        ("f16", None)
    } else if p == "bf16" {
        ("bf16", None)
    } else if p == "mxfp4" {
        ("auto", None)
    } else if p.starts_with('q') || p.contains("k_m") || p.contains("k_s") {
        ("f16", Some(p.to_ascii_uppercase()))
    } else {
        ("f16", None)
    };

    let base_gguf = hf_dir.join(format!("converted-{outtype}.gguf"));
    if !base_gguf.is_file() {
        let converter = std::env::var("LLAMACPP_CONVERT_PY")
            .unwrap_or_else(|_| "/opt/llama.cpp/convert_hf_to_gguf.py".into());
        if !Path::new(&converter).is_file() {
            return Err(ServeBenchError::MissingHfConverter {
                hf_dir: hf_dir.to_path_buf(),
                converter,
            });
        }
        let out = Command::new("python3")
            .args([
                converter.as_str(),
                hf_dir.to_string_lossy().as_ref(),
                "--outfile",
                base_gguf.to_string_lossy().as_ref(),
                "--outtype",
                outtype,
            ])
            .output()
            .map_err(|source| ServeBenchError::SpawnProcess {
                program: "convert_hf_to_gguf.py".into(),
                source,
            })?;
        if !out.status.success() {
            return Err(ServeBenchError::SubprocessFailed {
                program: "convert_hf_to_gguf.py".into(),
                code: out.status.code(),
                stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
            });
        }
    }
    let Some(kq) = kquant else {
        return Ok(base_gguf);
    };
    let quant_gguf = hf_dir.join(format!("converted-{}.gguf", kq.to_ascii_lowercase()));
    if !quant_gguf.is_file() {
        let quant_bin =
            std::env::var("LLAMA_QUANTIZE_BIN").unwrap_or_else(|_| "llama-quantize".into());
        let out = Command::new(&quant_bin)
            .args([
                base_gguf.to_string_lossy().as_ref(),
                quant_gguf.to_string_lossy().as_ref(),
                &kq,
            ])
            .output()
            .map_err(|source| ServeBenchError::SpawnProcess {
                program: quant_bin.clone(),
                source,
            })?;
        if !out.status.success() {
            return Err(ServeBenchError::SubprocessFailed {
                program: quant_bin,
                code: out.status.code(),
                stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
            });
        }
    }
    Ok(quant_gguf)
}

/// Build exact server command-line `argv` for `spec` on `127.0.0.1:<port>`.
pub(crate) fn build_server_argv(
    spec: &ServerLaunchSpec,
    port: u16,
    resolved_gguf: Option<&Path>,
) -> Vec<String> {
    let max_seq = spec.max_seq();
    match spec.framework {
        ServeFramework::Poot => vec![
            spec.server_bin.clone(),
            spec.model_path.to_string_lossy().into_owned(),
            format!("127.0.0.1:{port}"),
            "--backend".into(),
            spec.backend.clone(),
            "--rows".into(),
            spec.concurrency.to_string(),
            "--max-seq".into(),
            max_seq.to_string(),
        ],
        ServeFramework::Llamacpp => {
            let gguf = resolved_gguf.unwrap_or(&spec.model_path);
            let mut argv = vec![
                spec.server_bin.clone(),
                "-lv".into(),
                "4".into(),
                "-m".into(),
                gguf.to_string_lossy().into_owned(),
                "--host".into(),
                "127.0.0.1".into(),
                "--port".into(),
                port.to_string(),
                "-ngl".into(),
                "99".into(),
                "--parallel".into(),
                spec.concurrency.to_string(),
                "-c".into(),
                spec.concurrency.saturating_mul(max_seq).to_string(),
            ];
            if let Some(ov) = &spec.override_tensor
                && !ov.trim().is_empty()
            {
                argv.push("--override-tensor".into());
                argv.push(ov.clone());
            }
            argv
        }
        ServeFramework::Vllm => {
            let mut argv = vec![
                spec.server_bin.clone(),
                "-m".into(),
                "vllm.entrypoints.openai.api_server".into(),
                "--model".into(),
                spec.model_path.to_string_lossy().into_owned(),
                "--host".into(),
                "127.0.0.1".into(),
                "--port".into(),
                port.to_string(),
                "--dtype".into(),
                vllm_dtype(&spec.precision).into(),
                "--max-num-seqs".into(),
                spec.concurrency.to_string(),
                "--max-model-len".into(),
                max_seq.to_string(),
                "--gpu-memory-utilization".into(),
                spec.gpu_mem_util.to_string(),
                "--no-enable-prefix-caching".into(),
            ];
            if let Some(q) = vllm_quantization(&spec.precision) {
                argv.push("--quantization".into());
                argv.push(q.into());
            }
            argv
        }
    }
}

/// Detect the accelerator backend `llama-server` actually initialized from its startup log, refusing silent CPU fallback.
pub(crate) fn detect_llamacpp_backend(log_text: &str) -> ServeBenchResult<&'static str> {
    const MARKERS: &[(&str, &str)] = &[
        ("ROCm devices", "rocm"),
        ("loaded ROCm backend", "rocm"),
        ("loaded HIP backend", "rocm"),
        ("- ROCm0", "rocm"),
        ("- HIP0", "rocm"),
        ("CUDA devices", "cuda"),
        ("loaded CUDA backend", "cuda"),
        ("- CUDA0", "cuda"),
        ("ggml_vulkan: Found", "vulkan"),
        ("loaded Vulkan backend", "vulkan"),
        ("- Vulkan0", "vulkan"),
        ("ggml_metal_init", "metal"),
        ("loaded Metal backend", "metal"),
        ("- Metal", "metal"),
    ];
    let mut best: Option<(usize, &'static str)> = None;
    for &(needle, backend) in MARKERS {
        if let Some(pos) = log_text.find(needle)
            && best.is_none_or(|(prev_pos, _)| pos < prev_pos)
        {
            best = Some((pos, backend));
        }
    }
    best.map(|(_, b)| b)
        .ok_or(ServeBenchError::LlamacppNoAcceleratorBackend)
}

/// Running server child process managed inside its own process group.
pub(crate) struct RunningServer {
    child: Child,
    pub(crate) port: u16,
    pub(crate) log_path: PathBuf,
    framework: ServeFramework,
}

impl RunningServer {
    /// Spawn the configured server process in a new process group before waiting for `/health`.
    /// This lets the caller attach [`super::observer::LiveObserver`] to `server.pid()` immediately at spawn
    /// so `load` memory ticks are captured while weights load!
    pub(crate) fn spawn(spec: &ServerLaunchSpec) -> ServeBenchResult<Self> {
        let port = allocate_free_loopback_port()?;
        let gguf = if spec.framework == ServeFramework::Llamacpp {
            Some(resolve_gguf_for_llamacpp(
                &spec.model_path,
                &spec.precision,
            )?)
        } else {
            None
        };
        let argv = build_server_argv(spec, port, gguf.as_deref());
        let log_path = std::env::temp_dir().join(format!(
            "poot-serve-bench-{}-{}-{}.log",
            spec.framework.as_str(),
            std::process::id(),
            port
        ));
        let log_out =
            File::create(&log_path).map_err(|source| ServeBenchError::CreateServerLog {
                path: log_path.clone(),
                source,
            })?;
        let log_err = log_out.try_clone()?;

        let mut cmd = Command::new(&argv[0]);
        cmd.args(&argv[1..])
            .stdin(Stdio::null())
            .stdout(Stdio::from(log_out))
            .stderr(Stdio::from(log_err))
            .process_group(0);

        let child = cmd
            .spawn()
            .map_err(|source| ServeBenchError::SpawnProcess {
                program: format!("{} ({})", spec.framework.as_str(), argv[0]),
                source,
            })?;

        Ok(Self {
            child,
            port,
            log_path,
            framework: spec.framework,
        })
    }

    pub(crate) fn pid(&self) -> u32 {
        self.child.id()
    }

    /// Poll `GET /health` until HTTP 200 or early child exit / timeout.
    pub(crate) fn wait_healthy(
        &mut self,
        clock: &dyn Clock,
        spec: &ServerLaunchSpec,
    ) -> ServeBenchResult<()> {
        let timeout = spec.health_timeout.unwrap_or(DEFAULT_HEALTH_TIMEOUT);
        let deadline = clock.deadline(timeout);
        let client = reqwest::blocking::Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(5))
            .build()?;
        let health_url = format!("http://127.0.0.1:{}/health", self.port);

        while clock.monotonic() < deadline {
            if let Some(status) = self.child.try_wait()? {
                let tail = self.log_tail(12);
                return Err(ServeBenchError::ServerExitedBeforeHealthy {
                    framework: self.framework.as_str(),
                    status,
                    log_tail: tail,
                });
            }
            if let Ok(resp) = client.get(&health_url).send()
                && resp.status() == reqwest::StatusCode::OK
            {
                return Ok(());
            }
            clock.sleep(Duration::from_millis(250));
        }
        let tail = self.log_tail(12);
        Err(ServeBenchError::ServerHealthTimeout {
            framework: self.framework.as_str(),
            timeout_s: timeout.as_secs(),
            log_tail: tail,
        })
    }

    /// Query server identity, version, slots, and model API id after `/health` succeeds.
    pub(crate) fn query_metadata(
        &self,
        spec: &ServerLaunchSpec,
    ) -> ServeBenchResult<ServerMetadata> {
        let client = reqwest::blocking::Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(10))
            .build()?;
        let get_json = |path: &str| -> ServeBenchResult<serde_json::Value> {
            let url = format!("http://127.0.0.1:{}{path}", self.port);
            let resp =
                client
                    .get(&url)
                    .send()
                    .map_err(|source| ServeBenchError::EndpointRequest {
                        route: path.to_string(),
                        source,
                    })?;
            if !resp.status().is_success() {
                return Err(ServeBenchError::EndpointStatus {
                    route: path.to_string(),
                    status: resp.status().as_u16(),
                });
            }
            resp.json::<serde_json::Value>().map_err(|source| {
                ServeBenchError::EndpointInvalidJson {
                    route: path.to_string(),
                    source,
                }
            })
        };

        let models = get_json("/v1/models")?;
        let model_api_id = models
            .get("data")
            .and_then(|d| d.as_array())
            .and_then(|arr| arr.first())
            .and_then(|m| m.get("id"))
            .and_then(|id| id.as_str())
            .filter(|s| !s.is_empty())
            .ok_or_else(|| ServeBenchError::MissingEndpointField {
                endpoint: "/v1/models",
                field: "data[0].id".into(),
                payload: models.to_string(),
            })?
            .to_string();

        match spec.framework {
            ServeFramework::Poot => {
                let id_val = get_json("/v1/identity")?;
                let Some(mut id_obj) = id_val.as_object().cloned() else {
                    return Err(ServeBenchError::MissingEndpointField {
                        endpoint: "/v1/identity",
                        field: "json_object".into(),
                        payload: id_val.to_string(),
                    });
                };
                const REQUIRED: &[&str] = &[
                    "build_sha",
                    "build_profile",
                    "build_features",
                    "rustc_version",
                    "family",
                    "precision",
                    "adapter",
                    "driver_version",
                    "checkpoint_digest",
                    "compute_dtype",
                ];
                let missing: Vec<&str> = REQUIRED
                    .iter()
                    .copied()
                    .filter(|k| !id_obj.contains_key(*k))
                    .collect();
                if !missing.is_empty() {
                    return Err(ServeBenchError::MissingEndpointField {
                        endpoint: "/v1/identity",
                        field: missing.join(", "),
                        payload: id_val.to_string(),
                    });
                }
                let reported_precision = id_obj
                    .remove("precision")
                    .and_then(|v| v.as_str().map(String::from))
                    .unwrap_or_else(|| spec.precision.clone());
                let metrics = get_json("/metrics")?;
                let slots = metrics
                    .get("slot_capacity")
                    .and_then(|v| v.as_u64())
                    .and_then(|v| u32::try_from(v).ok())
                    .ok_or_else(|| ServeBenchError::MissingEndpointField {
                        endpoint: "/metrics",
                        field: "slot_capacity".into(),
                        payload: metrics.to_string(),
                    })?;
                Ok(ServerMetadata {
                    model_api_id,
                    server_slots: slots,
                    precision: reported_precision,
                    backend: spec.backend.clone(),
                    framework_version: None,
                    poot_identity: Some(id_obj),
                    caveats: Vec::new(),
                })
            }
            ServeFramework::Llamacpp => {
                let log_text = std::fs::read_to_string(&self.log_path).unwrap_or_default();
                let backend = detect_llamacpp_backend(&log_text)?.to_string();
                let props = get_json("/props")?;
                let build_info = props
                    .get("build_info")
                    .and_then(|v| v.as_str())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| ServeBenchError::MissingEndpointField {
                        endpoint: "/props",
                        field: "build_info".into(),
                        payload: props.to_string(),
                    })?
                    .to_string();
                Ok(ServerMetadata {
                    model_api_id,
                    server_slots: spec.concurrency,
                    precision: spec.precision.clone(),
                    backend,
                    framework_version: Some(build_info),
                    poot_identity: None,
                    caveats: vec![
                        "llama-server: one context split over the slots; prompt cache off".into(),
                    ],
                })
            }
            ServeFramework::Vllm => {
                let ver_json = get_json("/version")?;
                let ver = ver_json
                    .get("version")
                    .and_then(|v| v.as_str())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| ServeBenchError::MissingEndpointField {
                        endpoint: "/version",
                        field: "version".into(),
                        payload: ver_json.to_string(),
                    })?
                    .to_string();
                Ok(ServerMetadata {
                    model_api_id,
                    server_slots: spec.concurrency,
                    precision: spec.precision.clone(),
                    backend: "cuda".into(),
                    framework_version: Some(ver),
                    poot_identity: None,
                    caveats: vec![format!(
                        "vLLM KV pool at gpu_memory_utilization={} inflates external VRAM; prefix caching disabled",
                        spec.gpu_mem_util
                    )],
                })
            }
        }
    }

    pub(crate) fn log_tail(&self, max_lines: usize) -> String {
        let Ok(text) = std::fs::read_to_string(&self.log_path) else {
            return String::new();
        };
        let lines: Vec<&str> = text.lines().collect();
        let start = lines.len().saturating_sub(max_lines);
        lines[start..].join(" | ")
    }

    /// Terminate the server's process group (`SIGTERM` then bounded wait, escalating to `SIGKILL`).
    pub(crate) fn shutdown(&mut self, clock: &dyn Clock) {
        if self.child.try_wait().ok().flatten().is_none() {
            let pgid = self.child.id() as libc::pid_t;
            if pgid > 0 {
                // SAFETY: `child` was spawned with `process_group(0)`, so its PID equals its own PGID.
                unsafe {
                    let _ = libc::killpg(pgid, libc::SIGTERM);
                }
            }
            let deadline = clock.deadline(Duration::from_secs(15));
            while clock.monotonic() < deadline {
                if self.child.try_wait().ok().flatten().is_some() {
                    break;
                }
                clock.sleep(Duration::from_millis(100));
            }
            if self.child.try_wait().ok().flatten().is_none() && pgid > 0 {
                // SAFETY: process group `pgid` belongs to our spawned server child that ignored SIGTERM.
                unsafe {
                    let _ = libc::killpg(pgid, libc::SIGKILL);
                }
                let _ = self.child.wait();
            }
        }
        let _ = std::fs::remove_file(&self.log_path);
    }
}

impl Drop for RunningServer {
    fn drop(&mut self) {
        let clock = crate::clock::SystemClock::start();
        self.shutdown(&clock);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn server_argv_sets_exact_slots_context_and_engine_flags() {
        let spec_poot = ServerLaunchSpec {
            framework: ServeFramework::Poot,
            server_bin: "/bin/poot-serve".into(),
            model_path: PathBuf::from("/models/Qwen4"),
            precision: "q6_k".into(),
            backend: "rocm".into(),
            concurrency: 4,
            max_prompt_tokens: 8192,
            output_tokens: 128,
            gpu_mem_util: 0.85,
            override_tensor: None,
            health_timeout: None,
        };
        let poot_argv = build_server_argv(&spec_poot, 9001, None);
        assert_eq!(
            poot_argv,
            vec![
                "/bin/poot-serve",
                "/models/Qwen4",
                "127.0.0.1:9001",
                "--backend",
                "rocm",
                "--rows",
                "4",
                "--max-seq",
                "8832",
            ]
        );

        let mut spec_llama = spec_poot.clone();
        spec_llama.framework = ServeFramework::Llamacpp;
        spec_llama.server_bin = "llama-server".into();
        spec_llama.override_tensor = Some("per_layer_token_embd=CPU".into());
        let llama_argv = build_server_argv(
            &spec_llama,
            9002,
            Some(Path::new("/models/Qwen4/qwen4-00001-of-00002.gguf")),
        );
        assert!(llama_argv.iter().any(|i| i == "-lv"));
        assert!(llama_argv.iter().any(|i| i == "--override-tensor"));
        assert!(llama_argv.iter().any(|i| i == "per_layer_token_embd=CPU"));
        // -c splits across 4 parallel slots: 4 * 8832 = 35328
        assert!(llama_argv.iter().any(|i| i == "35328"));

        let mut spec_vllm = spec_poot;
        spec_vllm.framework = ServeFramework::Vllm;
        spec_vllm.server_bin = "/opt/venvs/vllm/bin/python".into();
        spec_vllm.precision = "gptq-int4".into();
        let vllm_argv = build_server_argv(&spec_vllm, 9003, None);
        assert!(vllm_argv.iter().any(|i| i == "--no-enable-prefix-caching"));
        assert!(vllm_argv.iter().any(|i| i == "gptq"));
    }

    #[test]
    fn llamacpp_backend_detector_identifies_rocm_cuda_vulkan_and_rejects_cpu_fallback() {
        assert_eq!(
            detect_llamacpp_backend(
                "ggml_cuda_init: found 1 ROCm devices:\n  Device 0: Radeon 8060S"
            )
            .unwrap(),
            "rocm"
        );
        assert_eq!(
            detect_llamacpp_backend(
                "ggml_cuda_init: found 1 CUDA devices:\n  Device 0: RTX PRO 6000"
            )
            .unwrap(),
            "cuda"
        );
        assert_eq!(
            detect_llamacpp_backend("ggml_vulkan: Found 1 Vulkan devices").unwrap(),
            "vulkan"
        );
        assert_eq!(
            detect_llamacpp_backend(
                "I load_backend: loaded Vulkan backend from libggml-vulkan.so\n\
                 I load_backend: loaded CPU backend from libggml-cpu-zen4.so\n\
                 I cmn common_param: - Vulkan0 : AMD Radeon 8060S Graphics"
            )
            .unwrap(),
            "vulkan"
        );
        let err = detect_llamacpp_backend(
            "I load_backend: loaded CPU backend from libggml-cpu-zen4.so\n\
             llama_model_loader: loaded meta data with 32 key-value pairs",
        )
        .unwrap_err();
        assert!(err.to_string().contains("no accelerator backend"), "{err}");
    }

    #[test]
    fn resolve_gguf_picks_first_shard_of_split_set() {
        let dir = crate::progress::OwnedTempDir::new("poot-gguf-shard").unwrap();
        let s1 = dir.path().join("Qwen4-35B-UD-Q6_K_XL-00001-of-00002.gguf");
        let s2 = dir.path().join("Qwen4-35B-UD-Q6_K_XL-00002-of-00002.gguf");
        std::fs::write(&s1, b"gguf1").unwrap();
        std::fs::write(&s2, b"gguf2").unwrap();
        assert_eq!(resolve_gguf_for_llamacpp(dir.path(), "q6_k").unwrap(), s1);
    }
}
