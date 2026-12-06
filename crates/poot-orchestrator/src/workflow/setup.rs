//! Preparing a pod for a sweep.

use super::{
    Context, Cursor, Db, Duration, Instant, Model, POD_PATH, Path, PathBuf, PodApi, PodState,
    Remote, Result, Run, RunArgs, anyhow, bail, expand_tilde, fmt, gather, hf, log, pod_state,
    repo_root, ssh,
};

/// The python runners are baked into the image too; sync every file of each runner's directory (its `run.py` and
/// the helper modules and data beside it) so a runner fixed after the image build is the one that runs. Only the
/// files directly in a runner directory go up; `__pycache__` and `tests/` are subdirectories and stay behind.
/// (The binary runners, candle and poot, are not scripts.)
pub(super) fn sync_python_runners<R: Remote + ?Sized>(remote: &R, bench: &Path) -> Result<()> {
    for runner in ["llamacpp", "vllm", "torch"] {
        let dir = bench.join("runners").join(runner);
        let mut files = Vec::new();
        for entry in std::fs::read_dir(&dir).with_context(|| format!("read {}", dir.display()))? {
            let path = entry?.path();
            if path.is_file() {
                files.push(path);
            }
        }
        files.sort();
        for file in files {
            remote.scp_up(
                file.to_str().unwrap(),
                &format!("/opt/benchmarks/runners/{runner}/"),
            )?;
        }
    }
    Ok(())
}

/// What became of the local Hugging Face token.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum TokenForwarding {
    NoToken,
    Forwarded { user: String },
    Withheld { why: String },
}

impl fmt::Display for TokenForwarding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoToken => f.write_str("no local HF token; only public repos will download"),
            Self::Forwarded { user } => {
                write!(
                    f,
                    "forwarded the local HF token of {user} (enables gated downloads)"
                )
            }
            Self::Withheld { why } => write!(
                f,
                "NOT forwarding the local HF token: {why}. Downloads on the pod are anonymous \
                 (gated repos will fail); refresh it with `hf auth login`"
            ),
        }
    }
}

/// Send the token file to the pod so gated repos download, once Hugging Face vouches for it: a stale token would
/// turn every download on the pod into a 401. scp'd as a file so the secret never lands in a command string that
/// ssh errors would log.
pub(super) fn forward_hf_token<R: Remote + ?Sized>(
    remote: &R,
    token_file: &Path,
    whoami: &hf::Whoami,
) -> Result<TokenForwarding> {
    let Ok(text) = std::fs::read_to_string(token_file) else {
        return Ok(TokenForwarding::NoToken);
    };
    let user = match whoami.user(text.trim()) {
        Ok(user) => user,
        Err(e) => {
            return Ok(TokenForwarding::Withheld {
                why: format!("{} ({e})", token_file.display()),
            });
        }
    };
    #[expect(
        clippy::disallowed_methods,
        reason = "legacy Remote::ssh_until takes std::time::Instant; pool paths use PodShell"
    )]
    let made = remote
        .ssh_until(
            "mkdir -p /root/.cache/huggingface",
            Instant::now() + Duration::from_secs(60),
        )
        .map_err(|e| anyhow!("{e:?}"))?;
    if !made.ok() {
        bail!("mkdir of the pod's HF cache failed: {}", made.stderr.trim());
    }
    remote.scp_up(
        token_file
            .to_str()
            .ok_or_else(|| anyhow!("{} is not UTF-8", token_file.display()))?,
        "/root/.cache/huggingface/token",
    )?;
    Ok(TokenForwarding::Forwarded { user })
}

pub(super) fn setup_pod(
    db: &Db,
    run: &Run,
    models: &[Model],
    poot_bin: &Path,
    ep: &ssh::Endpoint,
    a: &RunArgs,
    cursor: &Cursor,
) -> Result<()> {
    cursor.set(None, "upload");
    log("uploading the poot runner + syncing the current harness...");
    ep.scp_up(poot_bin.to_str().unwrap(), "/root/poot-bench-runner")?;
    ep.ssh_checked("chmod +x /root/poot-bench-runner")?;
    let bench = repo_root()?.join("benchmarks");
    for rel in [
        "run-sweep.sh",
        "runners.toml",
        "manifest.toml",
        "pyproject.toml",
        "uv.lock",
    ] {
        let src = bench.join(rel);
        if src.exists() {
            ep.scp_up(src.to_str().unwrap(), "/opt/benchmarks/")?;
        }
    }
    sync_python_runners(ep, &bench)?;
    for dir in ["harness", "schema", "prompts"] {
        let src = bench.join(dir);
        if src.exists() {
            ep.scp_up(src.to_str().unwrap(), "/opt/benchmarks/")?;
        }
    }
    ep.ssh_checked("chmod +x /opt/benchmarks/run-sweep.sh")?;
    // The sweep detaches via tmux. Baked into the image, but ensure it for older published images.
    ep.ssh("command -v tmux >/dev/null 2>&1 || (apt-get update -qq && apt-get install -y -qq tmux) 2>&1 | tail -2 || true")?;
    // Ensure the `hf` CLI. The slim image has no system pip, so install via uv into /root/.local/bin
    // (needs POD_PATH to find uv).
    ep.ssh(&format!("{POD_PATH} command -v hf >/dev/null 2>&1 || uv tool install --quiet huggingface_hub 2>&1 | tail -2 || true"))?;
    log(forward_hf_token(
        ep,
        Path::new(&expand_tilde("~/.cache/huggingface/token")),
        &hf::Whoami::new()?,
    )?
    .to_string());

    for m in models {
        cursor.set(Some(&m.id), "setup");
        let st = db.model_state(&run.id, &m.id)?;
        if st.setup_done {
            log(format!("  {} already set up", m.id));
            continue;
        }
        let base = sweep_run_id(db, run, &m.id)?;
        let dirs = run.model_snapshot_dirs(&base);
        if gather::repeats_present(&results_dir()?, &dirs).len() == dirs.len() {
            log(format!("  {} is fully gathered locally; no setup", m.id));
            continue;
        }
        let repo = m
            .hf_repo
            .as_deref()
            .ok_or_else(|| anyhow!("{} has no hf_repo", m.id))?;
        // Download to the dir the harness reads (local_dir, else id).
        let dst = format!("{}/{}", a.models_root(), m.dir_name());
        // Skip the download if the attached volume already holds the weights.
        let cached = a.network_volume_id.is_some()
            && ep
                .ssh(&format!("{} && echo Y || echo N", cached_probe(m, &dst)))?
                .stdout
                .contains('Y');
        if cached {
            log(format!(
                "  {} present on volume ({dst}); skipping download",
                m.id
            ));
        } else {
            let at = m
                .hf_revision
                .as_deref()
                .map_or_else(String::new, |r| format!(" at {r}"));
            log(format!("  fetching {} ({repo}{at}) -> {dst}", m.id));
            ep.ssh_checked(&download_command(m, repo, &dst))?;
        }
        // GGUF for llama.cpp (best-effort; a failure just makes that cell unsupported).
        if let Some(conv) = preconvert_command(m, &dst)
            && !ep.ssh(&conv)?.ok()
        {
            log(format!(
                "  GGUF convert for {} failed (llama.cpp cell will be skipped)",
                m.id
            ));
        }
        db.set_model_setup(&run.id, &m.id, true)?;
    }
    Ok(())
}

/// The `hf download` of one model into `dst`: its `hf_include` files only, or the whole repo when it names none,
/// at its `hf_revision` when it pins one.
pub(super) fn download_command(m: &Model, repo: &str, dst: &str) -> String {
    let include: String = m
        .hf_include
        .iter()
        .map(|pattern| format!(" --include '{pattern}'"))
        .collect();
    let revision = m
        .hf_revision
        .as_deref()
        .map(|revision| format!(" --revision {revision}"))
        .unwrap_or_default();
    format!(
        "{POD_PATH} hf download {repo}{revision} --local-dir {dst}{include} >/tmp/dl-{}.log 2>&1",
        m.id
    )
}

/// A shell test that `dst` already holds the model: its `weights_file`, else the HF `config.json`.
pub(super) fn cached_probe(m: &Model, dst: &str) -> String {
    let marker = m.weights_file.as_deref().unwrap_or("config.json");
    format!("test -f {dst}/{marker}")
}

/// The f16 GGUF conversion run on the pod for llama.cpp, for a model that needs one
/// ([`Model::needs_gguf_preconversion`]).
pub(super) fn preconvert_command(m: &Model, dst: &str) -> Option<String> {
    m.needs_gguf_preconversion().then(|| {
        format!(
            "test -f /opt/llama.cpp/convert_hf_to_gguf.py && /opt/tf-venv/bin/python \
             /opt/llama.cpp/convert_hf_to_gguf.py {dst} --outfile {dst}/{id}-f16.gguf --outtype f16 >/tmp/gguf-{id}.log 2>&1",
            id = m.id
        )
    })
}

/// Is the pod alive per the RunPod API? Needed because `ssh::Endpoint::ssh` returns `Ok` with empty
/// output for an unreachable host, so a pod deleted out-of-band would leave the sweep polling an empty
/// log until the hours-long timeout. `get_pod` errs on 404; a non-`RUNNING` desired status means
/// stopped or terminated. Callers require consecutive failures to ride out API blips.
pub(super) fn pod_alive<P: PodApi + ?Sized>(rp: &P, pid: &str) -> bool {
    // Only a definite answer (404, EXITED, TERMINATED) is "not alive"; an API blip is not.
    !matches!(pod_state(rp, pid, true), PodState::Gone)
}

/// The `bench run --run-id` of one model's sweep on the pod, and the stem of its result sets: the run's set id
/// (its own id, or the failed run it resumes) and the model.
pub(super) fn sweep_run_id(db: &Db, run: &Run, model: &str) -> Result<String> {
    Ok(format!("{}-{model}", db.set_id(&run.id)?))
}

/// The environment variable naming the results root; the harness resolves the same setting (`results_root.py`).
pub(super) const RESULTS_ENV: &str = "POOT_BENCH_RESULTS";

/// The local results root: `$POOT_BENCH_RESULTS`, else the git-ignored `benchmarks/results` of the checkout.
pub(crate) fn results_dir() -> Result<PathBuf> {
    Ok(results_dir_in(
        &repo_root()?,
        std::env::var_os(RESULTS_ENV).filter(|setting| !setting.is_empty()),
    ))
}

pub(super) fn results_dir_in(repo: &Path, setting: Option<std::ffi::OsString>) -> PathBuf {
    setting.map_or_else(|| repo.join("benchmarks").join("results"), PathBuf::from)
}
