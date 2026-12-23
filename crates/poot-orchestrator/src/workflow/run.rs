//! `run`: a client of the pool (ADR-0121 stage 3, design 8.2).
//!
//! `run` builds the runner, pins the image, commits one `bench` job per selected model with
//! everything the scheduler needs in `jobs.payload_json`, and follows the jobs' log files until the
//! plan ends. The scheduler service (or `poot-orchestrator scheduler`) leases pods and runs the sweeps.

use std::io::{Read as _, Seek as _, SeekFrom, Write as _};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail};

use crate::cli::{BURN_MARGIN_USD_PER_HOUR, RunArgs};
use crate::clock::{Clock, SystemClock, now_secs};
use crate::db::bench::BenchJobPayload;
use crate::db::pool::UploadSpec;
use crate::db::{Db, GpuClassConfig, JobKind, JobState, PoolJob};
use crate::gather;
use crate::image_resolve::{DigestResolver, RegistryV2Resolver, image_min_cuda, pin_image};
use crate::logging::{format_error_chain, log, logs_dir, set_log_sink};
use crate::manifest::{Model, parse_manifest, select_models};
use crate::plan::{PlanFile, load_plan_file};
use crate::runpod::{
    MAX_POD_AGE, RunPod, SpendGuard, SpendLimits, SpendPolicy, normalize_gpu_type_id,
};
use crate::scheduler::client::{derive_class_id, sha256_file, warn_if_scheduler_absent};
use crate::scheduler::decide::{
    DEFAULT_IDLE_TTL_SECS, DEFAULT_MAX_AGE_SECS, MAX_BOOT_DEADLINE_SECS, MIN_BOOT_DEADLINE_SECS,
};

use super::{
    Scratch, build_poot_runner, build_workspace_pod_binary, expand_tilde, patchelf_for_pod,
    patchelf_named_for_pod, repo_root, runpod_api_key, sh,
};

/// How often `run` polls SQLite and the job logs while following a submitted plan.
const CLIENT_POLL_INTERVAL: Duration = Duration::from_secs(2);

/// The environment variable naming the results root; the harness resolves the same setting (`results_root.py`).
pub(crate) const RESULTS_ENV: &str = "POOT_BENCH_RESULTS";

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

/// Refuse `--extend-set` unless every selected model already has a gathered set under it (checked before
/// anything is built or rented, as the legacy path did).
pub(super) fn extension_set(results: &Path, set: &str, models: &[Model]) -> Result<String> {
    for model in models {
        // A run of one repeat names its set without the `-r<N>` suffix.
        let bare = format!("{set}-{}", model.id);
        if !gather::set_is_complete(results, &bare)
            && !(1..=gather::MAX_EXTENDED_REPEATS)
                .any(|n| gather::set_is_complete(results, &format!("{bare}-r{n}")))
        {
            bail!(
                "--extend-set {set}: no gathered set of {} under {} (expected <date>-<gpu>-{}-<time>-r<N>)",
                model.id,
                results.display(),
                model.id
            );
        }
    }
    Ok(set.to_string())
}

/// `a` with its image tag resolved to the digest reference the pods are created from and the sweep records, so a
/// tag that moves mid-run cannot change the image.
pub(super) fn pin_run_image<R: DigestResolver + ?Sized>(
    resolver: &R,
    mut a: RunArgs,
) -> Result<RunArgs> {
    let image = crate::image_resolve::pin_image(resolver, &a.image)
        .with_context(|| format!("pin image {} to a digest", a.image))?;
    log(format!("image {} pinned to {image}", a.image));
    a.image = image;
    Ok(a)
}

/// The current harness as one tarball the pod unpacks under `/opt/benchmarks`: the same files the legacy setup
/// synced over scp (`run-sweep.sh`, the manifests, the harness/schema/prompts directories and each python
/// runner's direct files), so a harness fixed after the image build is the one that runs.
fn harness_bundle(repo: &Path, into: &Path) -> Result<PathBuf> {
    let bench = repo.join("benchmarks");
    let mut entries: Vec<String> = [
        "run-sweep.sh",
        "runners.toml",
        "manifest.toml",
        "pyproject.toml",
        "uv.lock",
        "harness",
        "schema",
        "prompts",
    ]
    .iter()
    .map(|name| name.to_string())
    .filter(|name| bench.join(name).exists())
    .collect();
    for runner in ["llamacpp", "vllm", "torch"] {
        let dir = bench.join("runners").join(runner);
        let Ok(read) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in read.flatten() {
            if entry.path().is_file() {
                entries.push(format!(
                    "runners/{runner}/{}",
                    entry.file_name().to_string_lossy()
                ));
            }
        }
    }
    if !entries.iter().any(|entry| entry == "run-sweep.sh") {
        bail!(
            "{} holds no run-sweep.sh; nothing to upload",
            bench.display()
        );
    }
    entries.sort();
    entries.dedup();
    let out = into.join("poot-harness.tar");
    let status = std::process::Command::new("tar")
        .arg("-cf")
        .arg(&out)
        .arg("-C")
        .arg(&bench)
        .args(&entries)
        .status()
        .context("spawn tar (harness bundle)")?;
    if !status.success() {
        bail!("tar of the harness bundle failed ({status})");
    }
    Ok(out)
}

/// The local Hugging Face token as an upload when Hugging Face vouches for it; a stale token must never reach a
/// pod (it would break even public downloads with a 401), so an unverifiable one is withheld with a message.
fn hf_token_upload() -> Result<Option<UploadSpec>> {
    let path = expand_tilde("~/.cache/huggingface/token");
    let token = std::fs::read_to_string(&path).unwrap_or_default();
    let token = token.trim();
    if token.is_empty() {
        log("no local HF token; only public repos will download");
        return Ok(None);
    }
    match crate::hf::Whoami::new()?.user(token) {
        Ok(user) => {
            log(format!(
                "forwarded the local HF token of {user} (enables gated downloads)"
            ));
            let (sha256, bytes) = sha256_file(Path::new(&path))?;
            Ok(Some(UploadSpec {
                local_path: path,
                remote_path: "/root/.cache/huggingface/token".to_string(),
                sha256,
                bytes,
                patchelf: false,
            }))
        }
        Err(crate::hf::WhoamiError::Rejected(status)) => {
            log(format!(
                "NOT forwarding the local HF token: Hugging Face rejected it (HTTP {status}). Downloads on \
                 the pod are anonymous (gated repos will fail); refresh it with `hf auth login`"
            ));
            Ok(None)
        }
        Err(e) => {
            log(format!(
                "NOT forwarding the local HF token: {e}. Downloads on the pod are anonymous (gated repos \
                 will fail); refresh it with `hf auth login`"
            ));
            Ok(None)
        }
    }
}

/// The hardware every `--extend-set` set was measured on, as one identity: sets of two hosts are two cells
/// (design 5.4, `Hardware` module), so a plan that would mix them is refused before anything is built.
pub(super) fn extend_host(
    results: &Path,
    set: &str,
    models: &[Model],
) -> Result<Option<crate::hardware::Hardware>> {
    let sets = crate::hardware::extended_sets(results, set, models)?;
    let mut pinned: Option<crate::hardware::Hardware> = None;
    for (dir, hardware) in &sets {
        match &pinned {
            None => pinned = Some(hardware.clone()),
            Some(known) if known == hardware => {}
            Some(known) => bail!(
                "--extend-set {set}: {dir} was measured on {hardware}, the other sets on {known}; sets of \
                 two hosts are different cells"
            ),
        }
    }
    Ok(pinned)
}

/// Remove the live-results mirrors (`results/*.partial`) that no unfinished bench job is still sweeping: a
/// scheduler that crashed or was killed leaves its mirror behind and nothing would ever gather or clear it.
fn gc_orphan_partials(db: &Db, results: &Path) {
    let removed = (|| -> Result<Vec<String>> {
        let mut active = Vec::new();
        for id in db.unfinished_run_ids()? {
            active.extend(db.snapshot_dirs(&id)?);
        }
        Ok(gather::remove_orphan_partials(results, &active)?)
    })();
    match removed {
        Ok(names) => names
            .iter()
            .for_each(|name| log(format!("removed orphan live-results mirror {name}"))),
        Err(e) => log(format!("orphan mirrors: {e:#}")),
    }
}

/// Compare what the balance lost since the plan's first create with what the ledger recorded (design 5.5):
/// a mismatch beyond the tolerance latches a `mismatch` halt. Best-effort: work is already done, and a next
/// create re-reads the balance. The settlement is concluded once ([`Db::conclude_spend_settlement`]), so the
/// scheduler's drain reconcile does not repeat a plan this client settled (POOT-1739). It runs when the plan's
/// last job is terminal, while its pool pod is typically still live: what the pod bills afterwards is not in
/// these figures and is never reconciled.
fn settle_plan(db: &Db, plan_id: &str, clock: &SystemClock) {
    if db.spend_settlement_concluded(plan_id).unwrap_or(false) {
        log(format!("spend already settled for {plan_id}"));
        return;
    }
    let guard = (|| -> Result<SpendGuard<'_>> {
        let rp = RunPod::new(runpod_api_key()?)?;
        let budget = db
            .latest_budget(plan_id)?
            .map(|row| (row.budget_usd, row.max_burn))
            .unwrap_or((0.0, 0.0));
        Ok(SpendGuard::new(
            rp,
            db,
            SpendPolicy {
                budget_usd: budget.0,
                max_burn_usd_per_hour: budget.1,
                max_pod_age: MAX_POD_AGE,
            },
            SpendLimits::STANDARD,
            now_secs,
        ))
    })();
    match guard {
        Ok(guard) => match guard.settle(plan_id, clock) {
            Ok((delta, ledger)) => log(format!(
                "spend settled through job end: the balance fell {delta:.2} USD, the ledger accounts for \
                 {ledger:.2} USD; the idle pod still bills until its teardown or its next lease, a span these \
                 figures do not cover"
            )),
            Err(e) => log(format!("spend not settled: {}", format_error_chain(&e))),
        },
        Err(e) => log(format!("spend not settled: {e:#}")),
    }
}

/// Seconds one repeat is estimated to take (design 7): the median of this model's last completed repeats on
/// this class, else half the configured per-repeat sweep timeout (the configured default with the design's 2x
/// pessimism factor folded in).
fn per_repeat_estimate(db: &Db, model: &str, class_id: &str, sweep_timeout_s: u64) -> i64 {
    let mut samples = db
        .completed_repeat_durations(model, class_id, 10)
        .unwrap_or_default();
    if samples.is_empty() {
        return (sweep_timeout_s / 2).max(60) as i64;
    }
    samples.sort_unstable();
    samples[samples.len() / 2].max(60)
}

/// What makes a submission the same request as an unfinished plan's (design 8.2, R2-F1/R2-F3/R3-F1): the
/// cells and everything that changes what they measure - the models, the repeats, the GPU class (image
/// digest, GPU types, clouds, container disk, CUDA floor, data centers, env), the price cap, the scenario,
/// the ref under test (`<git-ref>=<short sha>`, exactly what the job payload records), the results root, the
/// model root, `--extend-set` and the sweep timeout. The ref is compared as recorded, not as built bytes, so
/// the refusal is decidable before the build; `--poot-bin`, a dirty tree that does not move `--git-ref`, the
/// budget and the burn limit are deliberately **not** part of it: they bound what a run may spend or which
/// binary it hands the pod, they do not change the cells it would measure twice.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct SameRequest {
    /// The selected model ids, sorted and deduplicated.
    pub(crate) models: Vec<String>,
    pub(crate) repeats: u32,
    pub(crate) class_id: String,
    pub(crate) max_price_per_hour: Option<f64>,
    pub(crate) scenario: String,
    pub(crate) backend: Option<String>,
    pub(crate) framework: Option<String>,
    pub(crate) concurrency: Option<u32>,
    /// `<git-ref>=<short sha>`, the payload's recorded ref.
    pub(crate) git_ref: String,
    pub(crate) results_dir: String,
    pub(crate) models_root: String,
    pub(crate) extend_set: Option<String>,
    pub(crate) sweep_timeout_s: u64,
}

impl SameRequest {
    /// Does this job ask for everything this request asks for apart from its models? (`--extend-set` compares
    /// by the set id the job's stem carries, not just by the flag, and the ref by the payload's recorded
    /// `<ref>=<sha>` rather than by the built bytes, so it is known before the build.)
    pub(crate) fn matches(&self, job: &PoolJob) -> bool {
        if job.class_id != self.class_id
            || job.repeats != self.repeats
            || job.max_price_per_hour != self.max_price_per_hour
        {
            return false;
        }
        let Ok(payload) = job.bench_payload() else {
            return false;
        };
        payload.scenario == self.scenario
            && payload.backend == self.backend
            && payload.framework == self.framework
            && payload.concurrency == self.concurrency
            && payload.git_ref == self.git_ref
            && payload.results_dir == self.results_dir
            && payload.models_root == self.models_root
            && payload.sweep_timeout_s == self.sweep_timeout_s
            && extend_set_of(job, &payload) == self.extend_set
    }
}

/// The set an `--extend-set` job extends, recovered from its result-set stem (`<set>-<model>`), or `None` for
/// a fresh run.
fn extend_set_of(job: &PoolJob, payload: &crate::db::bench::BenchJobPayload) -> Option<String> {
    if !payload.extend_set {
        return None;
    }
    let model = job.model.as_deref()?;
    let stem = job.set_id.as_deref()?;
    stem.strip_suffix(&format!("-{model}")).map(str::to_string)
}

/// An unfinished `run-*` plan a new submission would duplicate (design 8.2, R2-F1).
#[derive(Debug)]
pub(crate) struct UnfinishedPlan {
    pub(crate) plan_id: String,
    /// The plan's jobs that are not terminal yet - what the scheduler is still working on.
    pub(crate) active: Vec<PoolJob>,
    /// How many jobs the plan has in all (terminal ones included).
    pub(crate) total_jobs: usize,
    /// This request's models that plan already runs or has run.
    pub(crate) overlap: Vec<String>,
}

/// The unfinished plan a submission of `request` would duplicate (design 8.2, R2-F1). Every `run-*` plan is
/// matched against **all** of its jobs, terminal ones included - a hard kill usually leaves a plan with some
/// jobs already `done`, and that plan is still the same request - and only the non-terminal jobs decide
/// "unfinished" and are printed in the message. A plan matches when every one of its jobs asks for what the
/// request asks for (class, repeats, price cap, scenario, recorded ref, results root, model root,
/// `--extend-set`, sweep timeout) **and** at least one cell of the request is among its cells: a plan of other models, or a
/// plan that has ended, is not a duplicate of anything.
pub(crate) fn unfinished_same_request(
    db: &Db,
    request: &SameRequest,
) -> Result<Option<UnfinishedPlan>> {
    unfinished_same_requests(db, std::slice::from_ref(request), false)
}

fn unfinished_same_requests(
    db: &Db,
    requests: &[SameRequest],
    allow_mixed_plan_active_overlap: bool,
) -> Result<Option<UnfinishedPlan>> {
    let mut by_plan: std::collections::BTreeMap<String, Vec<PoolJob>> = Default::default();
    for job in db.all_jobs()? {
        if job.kind == JobKind::Bench && job.plan_id.starts_with("run-") {
            by_plan.entry(job.plan_id.clone()).or_default().push(job);
        }
    }
    for (plan_id, jobs) in by_plan {
        let active: Vec<PoolJob> = jobs
            .iter()
            .filter(|job| !job.state.is_terminal())
            .cloned()
            .collect();
        if active.is_empty() {
            continue;
        }
        let overlap: Vec<String> = if jobs
            .iter()
            .all(|job| requests.iter().any(|req| req.matches(job)))
        {
            let mut seen = std::collections::HashSet::new();
            requests
                .iter()
                .flat_map(|req| {
                    req.models.iter().filter(|model| {
                        jobs.iter().any(|job| {
                            req.matches(job) && job.model.as_deref() == Some(model.as_str())
                        })
                    })
                })
                .filter(|model| seen.insert((*model).clone()))
                .cloned()
                .collect()
        } else if allow_mixed_plan_active_overlap {
            let mut seen = std::collections::HashSet::new();
            requests
                .iter()
                .flat_map(|req| {
                    req.models.iter().filter(|model| {
                        active.iter().any(|job| {
                            req.matches(job) && job.model.as_deref() == Some(model.as_str())
                        })
                    })
                })
                .filter(|model| seen.insert((*model).clone()))
                .cloned()
                .collect()
        } else {
            continue;
        };
        if overlap.is_empty() {
            continue;
        }
        return Ok(Some(UnfinishedPlan {
            plan_id,
            total_jobs: jobs.len(),
            active,
            overlap,
        }));
    }
    Ok(None)
}

fn format_unfinished_plan_refusal(plan: &UnfinishedPlan) -> String {
    let running = plan
        .active
        .iter()
        .map(|job| format!("{} ({})", job.id, job.state.as_str()))
        .collect::<Vec<_>>()
        .join(", ");
    format!(
        "an earlier run of the same request is unfinished: plan {} still has {} of its {} job(s) not \
         terminal - {running}. Its cells ({}) are part of this request, and nothing follows that plan \
         anymore (its client is gone; the scheduler keeps running its jobs to the end, and their result sets \
         land), so submitting these cells again would duplicate work and spend. Watch it with \
         `poot-orchestrator status` and run again once its jobs are terminal, or pass --allow-unfinished-plan \
         to submit anyway.",
        plan.plan_id,
        plan.active.len(),
        plan.total_jobs,
        plan.overlap.join(", "),
    )
}

/// The refusal itself: one testable decision point for design 8.2 (R2-F2). `--dry-run` rents nothing and
/// `--allow-unfinished-plan` is the operator's checked opt-in, so neither is ever refused; anything else is
/// refused while an unfinished plan of the same request still has one of its cells.
pub(crate) fn unfinished_plan_refusal(
    db: &Db,
    request: &SameRequest,
    dry_run: bool,
    allow_unfinished_plan: bool,
) -> Result<Option<String>> {
    if dry_run || allow_unfinished_plan {
        return Ok(None);
    }
    let Some(plan) = unfinished_same_request(db, request)? else {
        return Ok(None);
    };
    Ok(Some(format_unfinished_plan_refusal(&plan)))
}

/// Context identifying the target execution environment for [`plan_file_unfinished_refusal`].
pub(crate) struct PlanRefusalContext<'a> {
    pub(crate) recorded_git_ref: &'a str,
    pub(crate) results_dir: &'a Path,
    pub(crate) models_root: &'a str,
    pub(crate) sweep_timeout_s: u64,
}

/// Check every `(class_id, scenario, repeats)` group of a `<plan>.toml` against unfinished `run-*` plans
/// before image pinning or building the runner.
pub(crate) fn plan_file_unfinished_refusal(
    db: &Db,
    plan: &PlanFile,
    ctx: &PlanRefusalContext<'_>,
    dry_run: bool,
    allow_unfinished_plan: bool,
) -> Result<Option<String>> {
    if dry_run || allow_unfinished_plan {
        return Ok(None);
    }
    let price_by_class: std::collections::HashMap<&str, f64> = plan
        .gpu_classes
        .iter()
        .map(|c| (c.id.as_str(), c.max_price_per_hour))
        .collect();
    let mut groups: std::collections::BTreeMap<(String, String, u32), Vec<String>> =
        Default::default();
    for job in &plan.jobs {
        groups
            .entry((job.class_id.clone(), job.scenario.clone(), job.repeats))
            .or_default()
            .push(job.model.clone());
    }
    let results_dir_str = ctx.results_dir.to_string_lossy().into_owned();
    let mut requests = Vec::with_capacity(groups.len());
    for ((class_id, scenario, repeats), mut models) in groups {
        models.sort_unstable();
        models.dedup();
        requests.push(SameRequest {
            models,
            repeats,
            max_price_per_hour: price_by_class.get(class_id.as_str()).copied(),
            class_id,
            scenario,
            backend: None,
            framework: None,
            concurrency: None,
            git_ref: ctx.recorded_git_ref.to_string(),
            results_dir: results_dir_str.clone(),
            models_root: ctx.models_root.to_string(),
            extend_set: None,
            sweep_timeout_s: ctx.sweep_timeout_s,
        });
    }
    let Some(found) = unfinished_same_requests(db, &requests, true)? else {
        return Ok(None);
    };
    Ok(Some(format_unfinished_plan_refusal(&found)))
}

#[derive(Debug, thiserror::Error)]
enum RunPlanError {
    #[error("plan file {path} contains no jobs to run")]
    EmptyPlan { path: PathBuf },
    #[error("unknown --gpu-class {class_id:?} (not declared as [[gpu_class]] in manifest.toml)")]
    UnknownGpuClass { class_id: String },
    #[error("plan job {job_id:?} references unknown model {model_id:?} in manifest.toml")]
    UnknownPlanModel { job_id: String, model_id: String },
    #[error("plan model {model_id:?} has no hf_repo in manifest.toml")]
    MissingModelHfRepo { model_id: String },
}

/// Submit one `bench` job per selected model to the pool and follow them until the plan ends (design 4.2, 8.2).
pub(crate) fn cmd_run(db: Db, a: RunArgs) -> Result<()> {
    if let Some(plan_path) = a.plan.clone() {
        return cmd_run_plan(db, a, &plan_path);
    }
    let repo = repo_root()?;
    let manifest_path = repo.join("benchmarks").join("manifest.toml");
    let manifest = std::fs::read_to_string(&manifest_path)
        .with_context(|| format!("read {}", manifest_path.display()))?;
    let parsed_manifest = parse_manifest(&manifest)?;
    let named_class = match a.gpu_class.as_deref() {
        Some(cid) => Some(
            parsed_manifest
                .gpu_class(cid)
                .ok_or_else(|| RunPlanError::UnknownGpuClass {
                    class_id: cid.to_string(),
                })?
                .clone(),
        ),
        None => None,
    };
    let effective_max_price = a
        .max_price_per_hour
        .or_else(|| named_class.as_ref().map(|c| c.max_price_per_hour));
    // Refuse a plan with no burn limit before the (long) build. A dry run rents nothing, so it needs none.
    if !a.dry_run {
        a.spend.max_burn(effective_max_price)?;
    }
    let models = select_models(&parsed_manifest.models, a.models.as_deref())?;
    if models.is_empty() {
        bail!("no models selected");
    }
    log(format!(
        "models: {:?}",
        models.iter().map(|m| &m.id).collect::<Vec<_>>()
    ));
    let (gpu_types, clouds) = if let Some(ref c) = named_class {
        (
            c.gpu_types
                .iter()
                .map(|s| normalize_gpu_type_id(s).to_string())
                .collect(),
            c.clouds.clone(),
        )
    } else {
        (
            a.gpu_types
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|s| normalize_gpu_type_id(s).to_string())
                .collect(),
            a.cloud.tiers().iter().map(ToString::to_string).collect(),
        )
    };
    let mut a = a;
    if let Some(ref c) = named_class {
        a.image = c.image.clone();
        a.container_disk_gb = c.container_disk_gb;
        a.max_price_per_hour = effective_max_price;
    }
    let results = results_dir()?;
    // Refused here, before anything is built or rented (and by `--dry-run`).
    let mut pinned_host = None;
    if let Some(set) = a.extend_set.as_deref() {
        extension_set(&results, set, &models)?;
        pinned_host = extend_host(&results, set, &models)?;
    }

    // The ref's short sha, recorded in every job's payload as `<ref>=<sha>` (and compared by the refusal
    // below): `git rev-parse` is local and cheap, and needs no build.
    let sha = sh(
        std::process::Command::new("git")
            .args(["rev-parse", "--short", &a.git_ref])
            .current_dir(&repo),
        "git rev-parse",
    )?
    .trim()
    .to_string();

    // The image is pinned to a digest before any job row exists: pods are created from it and every result set
    // records it in `env.json`, so a result names the image it ran on. It is pinned before the build as well,
    // so the class id - part of what the refusal compares - is known without building anything (R3-F1).
    let resolver = RegistryV2Resolver::new()?;
    let a = pin_run_image(&resolver, a)?;
    let image_digest = crate::image_resolve::pinned_digest(&a.image)
        .unwrap_or(&a.image)
        .to_string();

    let clock = SystemClock::start();
    let now_s = clock.now().as_secs();
    let max_burn = a.spend.max_burn(a.max_price_per_hour)?;
    let models_root = a.models_root();
    let results_dir = results.to_string_lossy().into_owned();
    let harness_dir = repo.join("benchmarks").join("harness");
    let ssh_key = expand_tilde(&a.ssh_key);

    let boot_deadline_secs = named_class
        .as_ref()
        .and_then(|c| c.boot_deadline_min)
        .map(|m| (m as i64) * 60)
        .unwrap_or(a.provision_timeout_s as i64)
        .clamp(MIN_BOOT_DEADLINE_SECS, MAX_BOOT_DEADLINE_SECS);
    let min_cuda = match a.min_cuda_version {
        Some(floor) => Some(floor.to_string()),
        None => match named_class.as_ref().and_then(|c| c.min_cuda.clone()) {
            Some(floor) => Some(floor),
            None => match image_min_cuda(&resolver, &a.image) {
                Ok(Some(floor)) => {
                    log(format!(
                        "  {} declares a host CUDA floor of {floor}",
                        a.image
                    ));
                    Some(floor.to_string())
                }
                Ok(None) => None,
                Err(e) => {
                    log(format!("  image CUDA floor: {e}; no floor"));
                    None
                }
            },
        },
    };
    let mut class_cfg = GpuClassConfig {
        id: String::new(),
        gpu_types,
        clouds,
        image: a.image.clone(),
        container_disk_gb: a.container_disk_gb,
        gpu_count: named_class.as_ref().map_or(1, |c| c.gpu_count),
        min_cuda,
        max_price_per_hour: a.max_price_per_hour,
        idle_ttl_secs: named_class
            .as_ref()
            .map_or(DEFAULT_IDLE_TTL_SECS, |c| (c.idle_ttl_min as i64) * 60),
        boot_deadline_secs,
        max_age_secs: named_class
            .as_ref()
            .map_or(DEFAULT_MAX_AGE_SECS, |c| (c.max_age_h as i64) * 3600),
        data_centers: named_class
            .as_ref()
            .filter(|c| !c.data_centers.is_empty())
            .map(|c| c.data_centers.clone())
            .unwrap_or_else(|| a.data_center.clone().into_iter().collect()),
        env: std::collections::HashMap::new(),
        min_uplink_mbps: 1.0,
    };
    let class_id = derive_class_id(named_class.as_ref().map(|c| c.id.as_str()), &class_cfg);
    class_cfg.id.clone_from(&class_id);

    // Design 8.2's client contract (F2, R2-F1, R3-F1): one client submits a plan and follows it, and nothing
    // else does. A hard kill leaves an unfinished plan to the scheduler while `run` never resumes it, so
    // submitting cells that plan still works would buy the same work twice. Checked here, where the class id
    // and the recorded ref are known and **before anything is built** - a refused run costs no release build,
    // no scratch worktree and no job row (the first durable write is `gc_orphan_partials` below) - and before
    // anything is rented. `--dry-run` passes `true`, which the rule never refuses (tested), so it goes on to
    // build and return as it always did.
    let request = SameRequest {
        models: {
            let mut models: Vec<String> = models.iter().map(|m| m.id.clone()).collect();
            models.sort_unstable();
            models.dedup();
            models
        },
        repeats: a.repeats,
        class_id: class_id.clone(),
        max_price_per_hour: a.max_price_per_hour,
        scenario: a.scenario.clone(),
        backend: a.backend.clone(),
        framework: a.framework.clone(),
        concurrency: a.concurrency,
        git_ref: format!("{}={sha}", a.git_ref),
        results_dir: results_dir.clone(),
        models_root: models_root.to_string(),
        extend_set: a.extend_set.clone(),
        sweep_timeout_s: a.sweep_timeout_s,
    };
    if let Some(refusal) =
        unfinished_plan_refusal(&db, &request, a.dry_run, a.allow_unfinished_plan)?
    {
        bail!("{refusal}");
    }

    let is_native_serve =
        crate::serve_bench::runner::is_serve_scenario_in_manifest(&manifest_path, &a.scenario)?;

    let scratch = Scratch::new("run")?;
    let (poot_bin, pod_serve_uploads) = if is_native_serve {
        let serve_override = a.poot_serve_bin.as_deref().or(a.poot_bin.as_deref());
        let serve_bin = match serve_override {
            Some(p) => patchelf_named_for_pod(Path::new(p), &scratch.path().join("poot-serve"))?,
            None => {
                build_workspace_pod_binary("poot-serve", "poot-serve", &a.git_ref, &sha, &scratch)?
            }
        };
        let orch_bin = build_workspace_pod_binary(
            "poot-orchestrator",
            "poot-orchestrator",
            &a.git_ref,
            &sha,
            &scratch,
        )?;
        log(format!(
            "poot-serve: {} | poot-orchestrator worker: {} (ref {} = {sha})",
            serve_bin.display(),
            orch_bin.display(),
            a.git_ref
        ));
        let (serve_sha, serve_bytes) = sha256_file(&serve_bin)?;
        let (orch_sha, orch_bytes) = sha256_file(&orch_bin)?;
        let extra = vec![
            UploadSpec {
                local_path: serve_bin.to_string_lossy().into_owned(),
                remote_path: "/root/poot-serve".to_string(),
                sha256: serve_sha,
                bytes: serve_bytes,
                patchelf: false,
            },
            UploadSpec {
                local_path: orch_bin.to_string_lossy().into_owned(),
                remote_path: "/root/poot-orchestrator".to_string(),
                sha256: orch_sha,
                bytes: orch_bytes,
                patchelf: false,
            },
        ];
        // Also populate `PodTools::IMAGE.runner` with `serve_bin` so `PrepareBench`'s SHA-256 check validates the measured server binary!
        (serve_bin, extra)
    } else {
        let bin = match &a.poot_bin {
            // patchelf a prebuilt binary too: a nix-built one would fail execve on the pod (missing nix loader).
            Some(p) => patchelf_for_pod(Path::new(p), &scratch)?,
            None => build_poot_runner(&a.git_ref, &sha, &scratch)?,
        };
        log(format!(
            "poot runner: {} (ref {} = {sha})",
            bin.display(),
            a.git_ref
        ));
        (bin, Vec::new())
    };

    if a.dry_run {
        log("--dry-run: built + validated; not touching RunPod. Done.");
        return Ok(());
    }

    // Everything local the scheduler uploads when it leases a job: the runner (and serve binaries), the harness bundle and the
    // (vouched) HF token.
    let bundle = harness_bundle(&repo, scratch.path())?;
    let (runner_sha, runner_bytes) = sha256_file(&poot_bin)?;
    let (bundle_sha, bundle_bytes) = sha256_file(&bundle)?;
    let mut uploads = vec![
        UploadSpec {
            local_path: poot_bin.to_string_lossy().into_owned(),
            remote_path: crate::shell::PodTools::IMAGE.runner.to_string(),
            sha256: runner_sha.clone(),
            bytes: runner_bytes,
            patchelf: false,
        },
        UploadSpec {
            local_path: bundle.to_string_lossy().into_owned(),
            remote_path: "/root/poot-harness.tar".to_string(),
            sha256: bundle_sha,
            bytes: bundle_bytes,
            patchelf: false,
        },
    ];
    uploads.extend(pod_serve_uploads);
    if let Some(token) = hf_token_upload()? {
        uploads.push(token);
    }

    let plan_id = format!("run-{now_s}-{}", std::process::id());
    set_log_sink(&logs_dir().join(format!("{plan_id}.log")));
    // Mirrors a dead scheduler left behind belong to no live job: clear them before this plan's jobs
    // can be confused with them.
    gc_orphan_partials(&db, &results);
    db.spend_atomically(|| {
        db.admit_gpu_class(&class_cfg, now_s)?;
        Ok(())
    })?;

    let mut job_ids = Vec::with_capacity(models.len());
    let mut est_total = 0i64;
    for (n, m) in models.iter().enumerate() {
        let hf_repo = m
            .hf_repo
            .as_deref()
            .ok_or_else(|| anyhow!("{} has no hf_repo", m.id))?;
        let job_id = format!("{plan_id}-{n}");
        let stem = match a.extend_set.as_deref() {
            Some(set) => format!("{set}-{}", m.id),
            None => format!("{plan_id}-{}", m.id),
        };
        let per_repeat = per_repeat_estimate(&db, &m.id, &class_id, a.sweep_timeout_s);
        let est_s = per_repeat * i64::from(a.repeats);
        est_total += est_s;
        // Design 7: repeats x per-repeat estimate x 1.5, capped by the job's sweep timeout budget.
        let budget_s = est_s
            .saturating_mul(3)
            .saturating_div(2)
            .min((a.sweep_timeout_s as i64).saturating_mul(i64::from(a.repeats)));
        let payload = BenchJobPayload {
            model: m.id.clone(),
            hf_repo: hf_repo.to_string(),
            hf_include: m.hf_include.clone(),
            hf_revision: m.hf_revision.clone(),
            model_dir: format!("{models_root}/{}", m.dir_name()),
            weights_marker: m
                .weights_file
                .as_deref()
                .unwrap_or("config.json")
                .to_string(),
            needs_gguf: m.needs_gguf_preconversion(),
            scenario: a.scenario.clone(),
            git_ref: format!("{}={sha}", a.git_ref),
            image_digest: image_digest.clone(),
            models_root: models_root.to_string(),
            sweep_timeout_s: a.sweep_timeout_s,
            uploads: uploads.clone(),
            runner_sha: runner_sha.clone(),
            results_dir: results_dir.clone(),
            harness_dir: harness_dir.to_string_lossy().into_owned(),
            ssh_key: ssh_key.clone(),
            log_path: logs_dir()
                .join(format!("{job_id}.log"))
                .to_string_lossy()
                .into_owned(),
            extend_set: a.extend_set.is_some(),
            backend: a.backend.clone(),
            framework: a.framework.clone(),
            concurrency: a.concurrency,
            native_serve: is_native_serve,
            ..BenchJobPayload::default()
        };
        let job = PoolJob {
            id: job_id.clone(),
            plan_id: plan_id.clone(),
            kind: JobKind::Bench,
            class_id: class_id.clone(),
            state: JobState::Queued,
            budget_usd: a.spend.budget_usd,
            max_burn_usd_per_hour: max_burn,
            max_price_per_hour: a.max_price_per_hour,
            est_s,
            budget_s,
            give_up_at: a
                .give_up_after_min
                .map(|minutes| now_s + (minutes as i64) * 60),
            payload_json: serde_json::to_string(&payload)?,
            pod_id: None,
            lease_token: None,
            exit_code: None,
            reason: None,
            created_at: now_s,
            updated_at: now_s,
            started_at: None,
            ended_at: None,
            model: Some(m.id.clone()),
            set_id: Some(stem),
            // `--extend-set`: the sets already pin the host (design 5.4); a fresh run pins it at its
            // first gathered repeat inside the scheduler.
            host_identity: pinned_host.clone(),
            repeats: a.repeats,
            repeats_gathered: 0,
            attempts_charged: 0,
            retry_after: None,
        };
        db.insert_job(&job)?;
        job_ids.push(job_id);
    }

    log(format!(
        "submitted {} bench job(s) of plan {plan_id} on class {class_id} (budget={:.2} USD, repeats={}, \
         est={est_total}s total)",
        job_ids.len(),
        a.spend.budget_usd,
        a.repeats,
    ));
    warn_if_scheduler_absent(&db, now_s);
    follow_and_settle_plan(&db, &plan_id, &job_ids, &clock)
}

/// Submit every job of a `<plan>.toml` file across all of its `[[gpu_class]]` definitions and follow them
/// until the plan finishes (design 8.2).
fn cmd_run_plan(db: Db, a: RunArgs, plan_path: &Path) -> Result<()> {
    let plan: PlanFile = load_plan_file(plan_path)?;
    if plan.jobs.is_empty() {
        return Err(RunPlanError::EmptyPlan {
            path: plan_path.to_path_buf(),
        }
        .into());
    }
    let repo = repo_root()?;
    let manifest_path = repo.join("benchmarks").join("manifest.toml");
    let manifest_src = std::fs::read_to_string(&manifest_path)?;
    let manifest = parse_manifest(&manifest_src)?;
    for job in &plan.jobs {
        let model = manifest
            .model(&job.model)
            .ok_or_else(|| RunPlanError::UnknownPlanModel {
                job_id: job.id.clone(),
                model_id: job.model.clone(),
            })?;
        if model.hf_repo.is_none() {
            return Err(RunPlanError::MissingModelHfRepo {
                model_id: job.model.clone(),
            }
            .into());
        }
    }

    let sum_class_rates: f64 = plan.gpu_classes.iter().map(|c| c.max_price_per_hour).sum();
    let max_burn = a
        .spend
        .max_burn_usd_per_hour
        .unwrap_or(sum_class_rates + BURN_MARGIN_USD_PER_HOUR);
    let results = results_dir()?;
    let models_root = a.models_root();
    let sha = sh(
        std::process::Command::new("git")
            .args(["rev-parse", "--short", &a.git_ref])
            .current_dir(&repo),
        "git rev-parse",
    )?
    .trim()
    .to_string();
    let recorded_git_ref = format!("{}={sha}", a.git_ref);
    let refusal_ctx = PlanRefusalContext {
        recorded_git_ref: &recorded_git_ref,
        results_dir: &results,
        models_root,
        sweep_timeout_s: a.sweep_timeout_s,
    };
    if let Some(refusal) =
        plan_file_unfinished_refusal(&db, &plan, &refusal_ctx, a.dry_run, a.allow_unfinished_plan)?
    {
        bail!("{refusal}");
    }

    let resolver = RegistryV2Resolver::new()?;
    let mut pinned_images: std::collections::HashMap<String, String> =
        std::collections::HashMap::new();
    let mut class_configs: std::collections::HashMap<String, (GpuClassConfig, String)> =
        std::collections::HashMap::new();
    for c in &plan.gpu_classes {
        let pinned = if let Some(existing) = pinned_images.get(&c.image) {
            existing.clone()
        } else {
            let resolved = pin_image(&resolver, &c.image)?;
            log(format!("image {} pinned to {resolved}", c.image));
            pinned_images.insert(c.image.clone(), resolved.clone());
            resolved
        };
        let digest = crate::image_resolve::pinned_digest(&pinned)
            .unwrap_or(&pinned)
            .to_string();
        let mut cfg = c.to_pool_config(pinned.clone());
        if cfg.min_cuda.is_none()
            && let Ok(Some(floor)) = image_min_cuda(&resolver, &pinned)
        {
            cfg.min_cuda = Some(floor.to_string());
        }
        class_configs.insert(c.id.clone(), (cfg, digest));
    }

    let scratch = Scratch::new("run-plan")?;
    let poot_bin = match &a.poot_bin {
        Some(p) => patchelf_for_pod(Path::new(p), &scratch)?,
        None => build_poot_runner(&a.git_ref, &sha, &scratch)?,
    };
    log(format!(
        "poot runner: {} (ref {} = {sha})",
        poot_bin.display(),
        a.git_ref
    ));
    if a.dry_run {
        log(format!(
            "--dry-run: validated plan {} ({} job(s), {} class(es)); not touching RunPod. Done.",
            plan_path.display(),
            plan.jobs.len(),
            plan.gpu_classes.len()
        ));
        return Ok(());
    }

    let bundle = harness_bundle(&repo, scratch.path())?;
    let (runner_sha, runner_bytes) = sha256_file(&poot_bin)?;
    let (bundle_sha, bundle_bytes) = sha256_file(&bundle)?;
    let mut uploads = vec![
        UploadSpec {
            local_path: poot_bin.to_string_lossy().into_owned(),
            remote_path: crate::shell::PodTools::IMAGE.runner.to_string(),
            sha256: runner_sha.clone(),
            bytes: runner_bytes,
            patchelf: false,
        },
        UploadSpec {
            local_path: bundle.to_string_lossy().into_owned(),
            remote_path: "/root/poot-harness.tar".to_string(),
            sha256: bundle_sha,
            bytes: bundle_bytes,
            patchelf: false,
        },
    ];
    if let Some(token) = hf_token_upload()? {
        uploads.push(token);
    }

    let clock = SystemClock::start();
    let now_s = clock.now().as_secs();
    let results_dir_str = results.to_string_lossy().into_owned();
    let harness_dir = repo.join("benchmarks").join("harness");
    let ssh_key = expand_tilde(&a.ssh_key);
    let plan_id = format!("run-{now_s}-{}", std::process::id());
    set_log_sink(&logs_dir().join(format!("{plan_id}.log")));
    gc_orphan_partials(&db, &results);

    db.spend_atomically(|| {
        for (cfg, _) in class_configs.values() {
            db.admit_gpu_class(cfg, now_s)?;
        }
        Ok(())
    })?;

    let mut job_ids = Vec::with_capacity(plan.jobs.len());
    for (n, pjob) in plan.jobs.iter().enumerate() {
        let model = manifest
            .model(&pjob.model)
            .ok_or_else(|| RunPlanError::UnknownPlanModel {
                job_id: pjob.id.clone(),
                model_id: pjob.model.clone(),
            })?;
        let hf_repo = model
            .hf_repo
            .as_deref()
            .ok_or_else(|| RunPlanError::MissingModelHfRepo {
                model_id: pjob.model.clone(),
            })?;
        let (class_cfg, image_digest) = &class_configs[&pjob.class_id];
        let job_id = format!("{plan_id}-{n}");
        let stem = format!("{plan_id}-{n}-{}", model.id);
        let payload = BenchJobPayload {
            model: model.id.clone(),
            hf_repo: hf_repo.to_string(),
            hf_include: model.hf_include.clone(),
            hf_revision: model.hf_revision.clone(),
            model_dir: format!("{models_root}/{}", model.dir_name()),
            weights_marker: model
                .weights_file
                .as_deref()
                .unwrap_or("config.json")
                .to_string(),
            needs_gguf: model.needs_gguf_preconversion(),
            scenario: pjob.scenario.clone(),
            git_ref: format!("{}={sha}", a.git_ref),
            image_digest: image_digest.clone(),
            models_root: models_root.to_string(),
            sweep_timeout_s: a.sweep_timeout_s,
            uploads: uploads.clone(),
            runner_sha: runner_sha.clone(),
            results_dir: results_dir_str.clone(),
            harness_dir: harness_dir.to_string_lossy().into_owned(),
            ssh_key: ssh_key.clone(),
            log_path: logs_dir()
                .join(format!("{job_id}.log"))
                .to_string_lossy()
                .into_owned(),
            extend_set: false,
            ..BenchJobPayload::default()
        };
        let job = PoolJob {
            id: job_id.clone(),
            plan_id: plan_id.clone(),
            kind: JobKind::Bench,
            class_id: pjob.class_id.clone(),
            state: JobState::Queued,
            budget_usd: a.spend.budget_usd,
            max_burn_usd_per_hour: max_burn,
            max_price_per_hour: class_cfg.max_price_per_hour,
            est_s: pjob.est_s,
            budget_s: pjob.budget_s,
            give_up_at: a
                .give_up_after_min
                .map(|minutes| now_s + (minutes as i64) * 60),
            payload_json: serde_json::to_string(&payload)?,
            pod_id: None,
            lease_token: None,
            exit_code: None,
            reason: None,
            created_at: now_s,
            updated_at: now_s,
            started_at: None,
            ended_at: None,
            model: Some(model.id.clone()),
            set_id: Some(stem),
            host_identity: None,
            repeats: pjob.repeats,
            repeats_gathered: 0,
            attempts_charged: 0,
            retry_after: None,
        };
        db.insert_job(&job)?;
        job_ids.push(job_id);
    }

    log(format!(
        "submitted {} planned bench job(s) of plan {plan_id} across {} class(es) (budget={:.2} USD, \
         recommended={:.2} USD)",
        job_ids.len(),
        plan.gpu_classes.len(),
        a.spend.budget_usd,
        plan.recommended_budget_usd,
    ));
    warn_if_scheduler_absent(&db, now_s);
    follow_and_settle_plan(&db, &plan_id, &job_ids, &clock)
}

fn follow_and_settle_plan(
    db: &Db,
    plan_id: &str,
    job_ids: &[String],
    clock: &SystemClock,
) -> Result<()> {
    // Follow every job's log and state until the plan ends.
    let cancel = Arc::new(AtomicBool::new(false));
    {
        let cancel = Arc::clone(&cancel);
        let _ = ctrlc::set_handler(move || {
            cancel.store(true, Ordering::SeqCst);
        });
    }
    let mut offsets: Vec<u64> = vec![0; job_ids.len()];
    loop {
        if cancel.load(Ordering::SeqCst) {
            let now = now_secs();
            for job_id in job_ids {
                if let Some(job) = db.job(job_id)?
                    && !job.state.is_terminal()
                {
                    db.update_job_state(
                        job_id,
                        JobState::Cancelled,
                        Some(130),
                        Some("cancelled by user signal"),
                        now,
                    )?;
                }
            }
            bail!("run {plan_id} cancelled");
        }
        let mut all_terminal = true;
        for (job_id, offset) in job_ids.iter().zip(offsets.iter_mut()) {
            let Some(job) = db.job(job_id)? else {
                continue;
            };
            let Ok(payload) = job.bench_payload() else {
                continue;
            };
            *offset = print_new_lines(Path::new(&payload.log_path), *offset);
            if !job.state.is_terminal() {
                all_terminal = false;
            }
        }
        if all_terminal {
            break;
        }
        clock.sleep(CLIENT_POLL_INTERVAL);
    }

    let mut failed = Vec::new();
    for job_id in job_ids {
        let Some(job) = db.job(job_id)? else {
            continue;
        };
        if job.state == JobState::Failed {
            failed.push(format!(
                "{} ({}): {}",
                job_id,
                job.model.as_deref().unwrap_or("-"),
                job.reason.as_deref().unwrap_or("no reason recorded")
            ));
        } else if job.state == JobState::Cancelled {
            failed.push(format!("{job_id}: cancelled"));
        }
    }
    if failed.is_empty() {
        settle_plan(db, plan_id, clock);
        log(format!("run {plan_id}: every job done"));
        Ok(())
    } else {
        Err(anyhow!(
            "run {plan_id}: {} of {} job(s) failed:\n  {}",
            failed.len(),
            job_ids.len(),
            failed.join("\n  ")
        ))
    }
}

/// Print whatever `path` holds past `offset` and return the new offset (a file that does not exist yet is
/// simply skipped).
fn print_new_lines(path: &Path, offset: u64) -> u64 {
    let mut file = match std::fs::File::open(path) {
        Ok(file) => file,
        Err(_) => return offset,
    };
    let len = file.metadata().map(|m| m.len()).unwrap_or(0);
    if len <= offset || file.seek(SeekFrom::Start(offset)).is_err() {
        return offset;
    }
    let mut text = String::new();
    if file.read_to_string(&mut text).is_err() {
        return offset;
    }
    let mut stdout = std::io::stdout().lock();
    let _ = stdout.write_all(text.as_bytes());
    let _ = stdout.flush();
    offset + text.len() as u64
}
