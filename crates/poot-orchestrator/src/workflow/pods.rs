//! The pod operations the workflow needs, and pod-state decisions shared by every command.

use super::{
    ClaimAdmission, Context, CreateSpec, Db, GpuCatalog, HashMap, IntentOutcome, PathBuf, Pod,
    PodNotFound, PodOwnerPrefix, PodStatus, ReapProtection, Result, Run, RunPod, anyhow, bail, log,
    now_secs,
};

/// The RunPod operations that never spend: reads and deletes. Production is [`RunPod`]; tests fake it.
pub(crate) trait PodApi {
    fn get_pod(&self, id: &str) -> Result<Pod>;
    fn list_pods(&self) -> Result<Vec<Pod>>;
    /// The GPU catalog with each cloud's hourly price, for pricing a cloud before a create.
    fn gpu_catalog(&self) -> Result<GpuCatalog>;
    /// A pod that is already gone counts as deleted.
    fn delete_pod(&self, id: &str) -> Result<()>;
}

/// The operations that spend: renting a pod, and taking over one another run left. Production is the
/// [`SpendGuard`](crate::runpod::SpendGuard) (no other type can reach Runpod's create); tests fake it.
pub(crate) trait PodCreate: PodApi {
    /// Rent a pod. A [`CreateHold`](crate::runpod::CreateHold) error is a wait: an open create intent, this
    /// call's own or an earlier one of its GPU class, stands in the way.
    fn create_pod(&self, spec: &CreateSpec<'_>) -> Result<Pod>;
    /// One look at the account between polls: spend rate, due create intents, pod ages, the hard stop of a
    /// latched halt.
    fn tick(&self) -> Result<()>;
    /// Where create intent `intent` stands, after resolving whatever a pod list can resolve now.
    fn intent_outcome(&self, intent: i64) -> Result<IntentOutcome>;
    /// The spend half of one [`Db::claim_pod`], built right before it.
    fn claim_admission(&self) -> ClaimAdmission<'_>;
}

impl PodApi for RunPod {
    fn get_pod(&self, id: &str) -> Result<Pod> {
        RunPod::get_pod(self, id)
    }
    fn list_pods(&self) -> Result<Vec<Pod>> {
        RunPod::list_pods(self)
    }
    fn gpu_catalog(&self) -> Result<GpuCatalog> {
        RunPod::gpu_catalog(self)
    }
    fn delete_pod(&self, id: &str) -> Result<()> {
        RunPod::delete_pod(self, id)
    }
}

/// Prepend to on-pod commands that need uv / hf / the poot bin / cuda. A non-interactive ssh shell gets
/// sshd's reset PATH (it ignores the image ENV), so these dirs are missing; restore them. `$PATH` is
/// expanded by the remote shell, not locally.
pub(super) const POD_PATH: &str =
    "export PATH=\"/root/.local/bin:/root/.cargo/bin:/usr/local/cuda/bin:$PATH\"; ";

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

/// What to say when a command ends while the create of pod `pod_name` has no known outcome: the pod may exist,
/// and nothing is armed on it that would remove it.
pub(super) fn unresolved_create_warning(pod_name: &str) -> String {
    format!(
        "WARNING: pod {pod_name} may be billing: its create has no known outcome, so it has no pod-side TTL. Run \
         `poot-orchestrator reap` 2 minutes from now or later; it finds the pod and deletes it once its run has \
         ended"
    )
}

/// Say [`unresolved_create_warning`] for every open create intent of `run_id`. Returns whether there may be
/// one. Purely read-only (never writes to `state_meta`), so a contending writer cannot block signal teardown.
pub(super) fn warn_unresolved_creates(db: &Db, run_id: &str) -> bool {
    let read = db.open_intents().and_then(|open| {
        let mine: Vec<_> = open
            .into_iter()
            .filter(|intent| intent.plan_id == run_id)
            .collect();
        if mine.is_empty() {
            return Ok((None, mine));
        }
        Ok((db.existing_pod_owner_prefix()?, mine))
    });
    match read {
        Ok((owner, mine)) => {
            let mut warned = false;
            for intent in mine {
                let pod_name = match &owner {
                    Some(owner) => owner.intent_name(intent.id),
                    None => format!("intent i{}", intent.id),
                };
                log(unresolved_create_warning(&pod_name));
                warned = true;
            }
            warned
        }
        Err(e) => {
            log(format!(
                "WARNING: could not look for an unresolved create of {run_id} ({e:#}): a pod of it may be \
                 billing. Run `poot-orchestrator reap` 2 minutes from now or later"
            ));
            true
        }
    }
}

/// Say which runs of gone processes a claim of `pod_id` by `taker` ended ([`Db::claim_pod`]).
pub(super) fn log_taken_from(aborted: &[String], pod_id: &str, taker: &str) {
    for run in aborted {
        log(format!(
            "run {run}, whose process is gone, is aborted: its pod {pod_id} is run {taker}'s now"
        ));
    }
}

/// Delete a pod through the API. Callers record the pod as gone only after this returns `Ok`.
pub(super) fn delete_pod_confirmed<P: PodApi + ?Sized>(pods: &P, pod_id: &str) -> Result<()> {
    pods.delete_pod(pod_id).with_context(|| {
        format!(
            "pod {pod_id} was not deleted and may still be billing; retry with `reap` or delete it \
             on the RunPod dashboard"
        )
    })
}

/// The recorded hourly price when it is above `max`. A pod with no recorded price is never over: the cap is not
/// enforced on a price nobody knows.
pub(super) fn over_price_cap(cost_per_hr: Option<f64>, max: Option<f64>) -> Option<f64> {
    cost_per_hr.filter(|cost| max.is_some_and(|max| *cost > max))
}

/// Whether the kept-warm pod `pod_id` bills above `max`, by the price its `pods` record kept.
pub(super) fn warm_pod_over_cap(db: &Db, pod_id: &str, max: Option<f64>) -> Result<bool> {
    let cost = db.pod_record(pod_id)?.and_then(|pod| pod.cost_per_hr);
    Ok(over_price_cap(cost, max).is_some())
}

/// Delete a pod, then mark its `pods` record terminated. If the API refuses the delete the record stays
/// live and the error is returned.
pub(super) fn terminate_recorded_pod<P: PodApi + ?Sized>(
    db: &Db,
    pods: &P,
    pod_id: &str,
) -> Result<()> {
    delete_pod_confirmed(pods, pod_id)?;
    db.pod_confirmed_deleted(pod_id, now_secs())
}

#[derive(Debug, PartialEq)]
pub(crate) enum Resume {
    /// reuse this run; its pod is alive at (host, port).
    Reattach(String, u16),
    /// reuse this run once its pod publishes its endpoint: the pod is still booting, and a second one beside it
    /// would be paid for twice.
    AwaitBoot,
    /// reuse this run; it never provisioned a (live) pod - start the pod phase fresh.
    Reprovision,
    /// the run had a pod that RunPod says is gone; the in-flight sweep is lost - abort it and go on.
    AbortStale,
    /// RunPod could not say: the pod is not known to be gone, so the run and its pod are left alone.
    Leave,
}

/// What RunPod says about a run's recorded pod.
#[derive(Debug, PartialEq)]
pub(crate) enum PodState {
    /// Running with its SSH endpoint published.
    Ready(String, u16),
    /// Running without an endpoint yet, inside its provision window: still booting.
    Booting,
    /// RunPod says 404, or the pod is EXITED/TERMINATED, or it never published an endpoint in its window.
    Gone,
    /// The API call failed for any other reason: nothing is known about the pod.
    Unknown,
}

/// Classify a recorded pod. Only a definite answer makes it [`PodState::Gone`]; a pod that is still inside
/// `within_provision_window` and has no endpoint yet is booting, not gone.
pub(crate) fn pod_state<P: PodApi + ?Sized>(
    api: &P,
    pod_id: &str,
    within_provision_window: bool,
) -> PodState {
    match api.get_pod(pod_id) {
        Err(e) if e.downcast_ref::<PodNotFound>().is_some() => PodState::Gone,
        Err(_) => PodState::Unknown,
        Ok(pod) if matches!(pod.status, PodStatus::Exited | PodStatus::Terminated) => {
            PodState::Gone
        }
        Ok(pod) => match pod.ssh_endpoint() {
            Some((host, port)) => PodState::Ready(host, port),
            None if within_provision_window => PodState::Booting,
            None => PodState::Gone,
        },
    }
}

/// What one read says of a pod a `run` may take over without having it yet.
pub(super) enum Offer {
    /// RunPod publishes its ssh endpoint (host, port).
    Up(String, u16),
    /// RunPod answered that the pod is gone: 404, or the pod itself TERMINATED. Only this ends its record.
    Gone,
    /// It cannot be taken now, for this reason, and RunPod did not say it is gone: the read failed, the pod is
    /// stopped or in error, or it publishes no ssh endpoint.
    NotNow(String),
}

/// Ask RunPod about a pod on offer. Unlike [`pod_state`], which says whether a run's own pod is lost to it (and
/// whoever acts on that deletes the pod), this says that a pod is gone only when RunPod does.
pub(super) fn offered_pod<P: PodApi + ?Sized>(api: &P, pod_id: &str) -> Offer {
    match api.get_pod(pod_id) {
        Err(e) if e.downcast_ref::<PodNotFound>().is_some() => Offer::Gone,
        Err(e) => Offer::NotNow(format!("RunPod could not be asked about it: {e:#}")),
        Ok(pod) if pod.status == PodStatus::Terminated => Offer::Gone,
        Ok(pod) if matches!(pod.status, PodStatus::Exited | PodStatus::Error) => {
            Offer::NotNow(format!("RunPod reports it {}", pod.status))
        }
        Ok(pod) => match pod.ssh_endpoint() {
            Some((host, port)) => Offer::Up(host, port),
            None => Offer::NotNow(format!(
                "RunPod reports it {} with no SSH endpoint",
                pod.status
            )),
        },
    }
}

/// Decide how to handle a resumable run, given what RunPod says about its recorded pod.
pub(crate) fn resume_decision(run: &Run, pod: PodState) -> Resume {
    match (&run.pod_id, pod) {
        (Some(_), PodState::Ready(h, p)) => Resume::Reattach(h, p),
        (Some(_), PodState::Gone) => Resume::AbortStale,
        (Some(_), PodState::Booting) => Resume::AwaitBoot,
        (Some(_), PodState::Unknown) => Resume::Leave,
        (None, _) => Resume::Reprovision,
    }
}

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
