//! The pod operations the workflow needs, and pod-state decisions shared by every command.

use super::{
    Context, CreateSpec, HashMap, PathBuf, Pod, PodOwnerPrefix, ReapProtection, Result, RunPod,
    anyhow, bail,
};

/// The RunPod operations that never spend: reads and deletes. Production is [`RunPod`]; tests fake it.
/// (Reading one pod by id and the price catalog are read by the pool scheduler through [`RunPod`]
/// itself; no generic workflow path needs them since `run` moved onto the pool.)
///
/// Architectural cost note (R2-C3-010): one production impl ([`RunPod`]) and six test doubles covering
/// watchdog, reap protection, lagging cloud listings, and state-reset races without hitting live RunPod
/// billing APIs. Every production caller is generic over `<P: PodApi>` (zero `dyn` overhead).
pub(crate) trait PodApi {
    fn list_pods(&self) -> Result<Vec<Pod>>;
    /// A pod that is already gone counts as deleted.
    fn delete_pod(&self, id: &str) -> Result<()>;
}

/// The operation that spends: renting a pod. Production is the [`SpendGuard`](crate::runpod::SpendGuard)
/// (no other type can reach Runpod's create); tests fake it. The per-tick account duties a legacy `run` needed
/// this trait for moved to the pool scheduler (ADR-0121 stage 3).
pub(crate) trait PodCreate {
    /// Rent a pod. A [`CreateHold`](crate::runpod::CreateHold) error is a wait: an open create intent, this
    /// call's own or an earlier one of its GPU class, stands in the way.
    fn create_pod(
        &self,
        spec: &CreateSpec<'_>,
    ) -> std::result::Result<Pod, crate::runpod::SpendError>;
}

impl PodApi for RunPod {
    fn list_pods(&self) -> Result<Vec<Pod>> {
        Ok(RunPod::list_pods(self)?)
    }
    fn delete_pod(&self, id: &str) -> Result<()> {
        Ok(RunPod::delete_pod(self, id)?)
    }
}

/// Which pods to terminate from one cloud snapshot: those named under `owner` (this state
/// database's pods), minus the ones the DB protection snapshot covers. Normal reap excludes recorded pod
/// ids and the names of open create intents. `force` ignores all protection but still only selects this
/// database's pods.
pub(crate) fn reap_targets(
    pods: &[Pod],
    owner: &PodOwnerPrefix,
    protection: &ReapProtection,
    force: bool,
) -> Vec<String> {
    pods.iter()
        .filter(|p| owner.owns(&p.name))
        .filter(|p| {
            force
                || (!protection.pod_ids.iter().any(|id| id == &p.id)
                    && !protection.open_intent_names.contains(&p.name))
        })
        .map(|p| p.id.clone())
        .collect()
}

/// Delete a pod through the API. Callers record the pod as gone only after this returns `Ok`.
pub(crate) fn delete_pod_confirmed<P: PodApi + ?Sized>(pods: &P, pod_id: &str) -> Result<()> {
    pods.delete_pod(pod_id).with_context(|| {
        format!(
            "pod {pod_id} was not deleted and may still be billing; retry with `reap` or delete it \
             on the RunPod dashboard"
        )
    })
}

/// Delete a pod, then mark its `pods` record terminated. If the API refuses the delete the record stays
/// live and the error is returned.
/// Parse one `--env KEY=VAL` argument; the value may contain `=`.
pub(crate) fn parse_env_pair(raw: &str) -> Result<(String, String)> {
    let (k, v) = raw
        .split_once('=')
        .ok_or_else(|| anyhow!("--env expects KEY=VAL, got {raw:?}"))?;
    if k.is_empty() {
        bail!("--env key must be non-empty (got {raw:?})");
    }
    Ok((k.to_string(), v.to_string()))
}

/// Build the RunPod create-time `env` map for `exec`: defaults plus `--env` overrides, with
/// `PUBLIC_KEY` always last so SSH injection cannot be clobbered.
///
/// `NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics` must be set at container create time; a
/// post-start shell export does not unlock the NVIDIA Vulkan ICD on RunPod.
pub(crate) fn build_exec_create_env(
    pubkey: &str,
    extra: &[String],
) -> Result<HashMap<String, String>> {
    let mut env = HashMap::new();
    env.insert(
        "NVIDIA_DRIVER_CAPABILITIES".to_string(),
        "compute,utility,graphics".to_string(),
    );
    for raw in extra {
        let (k, v) = parse_env_pair(raw)?;
        env.insert(k, v);
    }
    env.insert("PUBLIC_KEY".to_string(), pubkey.trim().to_string());
    Ok(env)
}

pub(crate) fn expand_tilde(p: &str) -> String {
    if let Some(rest) = p.strip_prefix("~/")
        && let Ok(home) = std::env::var("HOME")
    {
        return format!("{home}/{rest}");
    }
    p.to_string()
}

/// The repo root, discovered from the current directory via `git rev-parse --show-toplevel`.
///
/// Never `CARGO_MANIFEST_DIR` (compile-time `env!` or runtime `std::env::var`): this is a real deployed
/// production binary (`cargo run` today per `benchmarks/justfile`, but nothing guarantees that stays true),
/// not a test harness cargo always relaunches fresh. A compile-time `env!` bakes this worktree's absolute
/// path into the compiled binary, and a shared compile cache (kache) that reuses that binary across
/// worktrees by source-content hash would then serve whichever worktree's path happened to compile it first
/// (card 530's build.rs fix; card 543 review) - `logging.rs`'s `state_dir` doc records the exact failure
/// shape for a split-identity bug like this. `CARGO_MANIFEST_DIR` the runtime env var is set by `cargo run`,
/// but not by a bare invocation of the built binary, so depending on it would just trade one silent-wrong
/// failure mode for a silent-missing one. `git rev-parse` reflects where the *process* actually runs from
/// (the same technique `cmd_exec`'s sha lookup and `poot-build-identity`'s build script already use), and a
/// checkout not found is a typed error - no caller may silently fall back to a baked or relative path.
pub(crate) fn repo_root() -> Result<PathBuf> {
    let root = sh(
        std::process::Command::new("git").args(["rev-parse", "--show-toplevel"]),
        "git rev-parse --show-toplevel (repo root)",
    )
    .context("poot-orchestrator must run from inside the poot git checkout")?;
    Ok(PathBuf::from(root.trim()))
}

pub(crate) fn sh(cmd: &mut std::process::Command, what: &str) -> Result<String> {
    let out = cmd.output().with_context(|| format!("spawn: {what}"))?;
    if !out.status.success() {
        return Err(anyhow!(
            "{what} failed (rc={:?})\n{}",
            out.status.code(),
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}
