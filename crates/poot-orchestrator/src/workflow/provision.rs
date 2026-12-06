//! Acquiring a pod: placement, price cap, CUDA floor and capacity retries.

use super::{
    Cancelled, CandidateDenied, CatalogPrice, Clock, CloudChoice, CloudType, CreateError,
    CreateHold, CreateSpec, CudaVersion, Db, Duration, GpuCatalog, HashMap, ImageLabels,
    IntentOutcome, MAX_POD_AGE, Pod, PodApi, PodCreate, PodOwnerPrefix, PodSsh, PodStatus,
    RegistryV2Resolver, Result, RunArgs, SpendRefusal, SystemTime, UNIX_EPOCH, Unrecoverable,
    anyhow, delete_pod_confirmed, gpu_class, image_min_cuda, is_rate_limited, is_unauthorized, log,
    unresolved_create_warning,
};

/// Margin added to the boot/provision timeout for create-time `POOT_DEADLINE_UNIX` (design 4.5).
pub(crate) const BOOT_DEADLINE_MARGIN_SECS: u64 = 5 * 60;

/// Pod-side dead-man limits injected into every create request's `env` (`POOT_DEADLINE_UNIX` and
/// `POOT_MAX_AGE_UNIX`, design 4.5).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DeadmanLimits {
    /// Ceiling on the initial boot deadline (`min(timeout_s + 5 min, boot_cap, max_age)`).
    pub(crate) boot_cap: Duration,
    /// Immutable maximum pod age (`POOT_MAX_AGE_UNIX = created + max_age`, capped at [`MAX_POD_AGE`]).
    pub(crate) max_age: Duration,
}

impl Default for DeadmanLimits {
    fn default() -> Self {
        Self {
            boot_cap: MAX_POD_AGE,
            max_age: MAX_POD_AGE,
        }
    }
}

/// Compute `(POOT_DEADLINE_UNIX, POOT_MAX_AGE_UNIX)` for a create sent at `now_secs`.
pub(crate) fn create_deadman_env(
    now_secs: i64,
    boot_timeout_s: u64,
    limits: DeadmanLimits,
) -> (i64, i64) {
    let max_age_secs = limits.max_age.min(MAX_POD_AGE).as_secs() as i64;
    let boot_cap_secs = limits.boot_cap.min(MAX_POD_AGE).as_secs() as i64;
    let boot_secs = (boot_timeout_s.saturating_add(BOOT_DEADLINE_MARGIN_SECS) as i64)
        .min(boot_cap_secs)
        .min(max_age_secs);
    (now_secs + boot_secs, now_secs + max_age_secs)
}

/// Provision settings shared by the bench sweep (`run`) and `exec`, both of which call `provision_pod`.
pub(crate) struct ProvisionCfg<'a> {
    pub(crate) gpu_types: &'a str,
    /// GPUs per pod (multi-GPU, e.g. tensor-parallel).
    pub(crate) gpu_count: u32,
    pub(crate) cloud: CloudChoice,
    /// The most a pod may bill per hour (USD); `None` has no cap. A pod RunPod prices above it is deleted at
    /// once and the cloud counts as a capacity miss.
    pub(crate) max_price_per_hour: Option<f64>,
    pub(crate) image: &'a str,
    pub(crate) container_disk_gb: u32,
    pub(crate) network_volume_id: Option<&'a str>,
    /// Data centers to pin the pod to (`dataCenterIds`); empty means no pin.
    pub(crate) data_center_ids: &'a [&'a str],
    /// Stop waiting for capacity after this long; `None` waits as long as it takes.
    pub(crate) give_up_after: Option<Duration>,
    pub(crate) timeout_s: u64,
    /// How often to ask whether the pod's SSH endpoint is published.
    pub(crate) poll_interval: Duration,
    /// The state database's pod prefix and the run the pods belong to; each attempt is one pod.
    pub(crate) owner: &'a PodOwnerPrefix,
    pub(crate) run_id: &'a str,
    /// The lowest host CUDA version a pod may report, or `None` for no filter (the default). Sent via RunPod REST
    /// v2 `gpu.minCudaVersion` (`major.minor`) and also verified on the pod's reported `cudaVersion` after create.
    pub(crate) min_cuda: Option<CudaVersion>,
    /// Pod-side dead-man limits (`POOT_DEADLINE_UNIX` and `POOT_MAX_AGE_UNIX`) written into every create body.
    pub(crate) deadman: DeadmanLimits,
}

/// The interval production waits between endpoint checks.
pub(super) const PROVISION_POLL_INTERVAL: Duration = Duration::from_secs(8);

/// How long to wait after terminating a pod that reports less CUDA than the floor, before the next attempt.
pub(super) const BELOW_FLOOR_PAUSE: Duration = Duration::from_secs(10);

/// A pod's reported CUDA version against the floor.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum CudaVerdict {
    /// No floor, or the pod reports at least the floor.
    Fine,
    /// The pod reports no (readable) CUDA version yet: the floor cannot be judged.
    Unknown,
    /// The pod reports this version, which is below the floor.
    Below(String),
}

/// Read the pod back from the API, log its GPU and reported CUDA version, and judge it against `floor`.
/// A `401` (`HaltKind::Key`) aborts provisioning immediately as [`Unrecoverable`].
pub(super) fn pod_cuda_verdict<P: PodApi + ?Sized>(
    pods: &P,
    pod_id: &str,
    gpu: &str,
    floor: Option<CudaVersion>,
) -> Result<CudaVerdict> {
    let reported = match pods.get_pod(pod_id) {
        Ok(pod) => pod.reported_cuda(),
        Err(e) => {
            if is_unauthorized(&e) {
                return Err(Unrecoverable(format!("get_pod {pod_id}: {e:#}")).into());
            }
            log(format!("  get_pod {pod_id}: {e}"));
            None
        }
    };
    log(format!(
        "  pod {pod_id}: {gpu}, CUDA {}",
        reported.as_deref().unwrap_or("not reported yet")
    ));
    let Some(floor) = floor else {
        return Ok(CudaVerdict::Fine);
    };
    let Some(text) = reported else {
        return Ok(CudaVerdict::Unknown);
    };
    Ok(match text.parse::<CudaVersion>() {
        Ok(found) if found >= floor => CudaVerdict::Fine,
        Ok(_) => CudaVerdict::Below(text),
        Err(e) => {
            log(format!("  {e}; the floor {floor} is not checked"));
            CudaVerdict::Unknown
        }
    })
}

/// Terminate the pod when it reports less CUDA than the floor, record that as a capacity miss and pause briefly.
/// Returns whether the pod was rejected (the caller then goes on to the next attempt).
pub(super) fn reject_below_floor<P: PodApi + ?Sized>(
    pods: &P,
    pod_id: &str,
    verdict: &CudaVerdict,
    floor: Option<CudaVersion>,
    clock: &dyn Clock,
    last: &mut anyhow::Error,
) -> Result<bool> {
    let (CudaVerdict::Below(found), Some(floor)) = (verdict, floor) else {
        return Ok(false);
    };
    log(format!(
        "  pod {pod_id} reports CUDA {found}, below the floor {floor}: terminating it and trying again"
    ));
    // A pod the API will not delete is still billing: stop here, do not open another.
    delete_pod_confirmed(pods, pod_id)?;
    *last = anyhow!("pod {pod_id} reports CUDA {found}, below the floor {floor}");
    clock.sleep(BELOW_FLOOR_PAUSE);
    Ok(true)
}

/// The host CUDA floor of a run: `--min-cuda-version` when given, else what the image declares through its
/// `org.poot.bench.min-cuda` label, else none. An unreachable registry or an unreadable label is logged and means
/// no floor: the check is an optimisation of where the pod lands, not a precondition.
pub(super) fn cuda_floor(explicit: Option<CudaVersion>, image: &str) -> Option<CudaVersion> {
    if explicit.is_some() {
        return explicit;
    }
    match RegistryV2Resolver::new() {
        Ok(registry) => floor_for(None, image, &registry),
        Err(e) => {
            log(format!("  image labels unavailable ({e}); no CUDA floor"));
            None
        }
    }
}

/// [`cuda_floor`] with the label source given.
pub(crate) fn floor_for(
    explicit: Option<CudaVersion>,
    image: &str,
    labels: &dyn ImageLabels,
) -> Option<CudaVersion> {
    if explicit.is_some() {
        return explicit;
    }
    match image_min_cuda(labels, image) {
        Ok(Some(floor)) => {
            log(format!("  {image} declares a host CUDA floor of {floor}"));
            Some(floor)
        }
        Ok(None) => None,
        Err(e) => {
            log(format!("  image CUDA floor: {e}; no floor"));
            None
        }
    }
}

/// Poll until a pod publishes its direct-TCP SSH endpoint (`ssh.direct`, the `22/tcp` mapping).
/// Heartbeat every ~60s: a large image takes minutes to pull. Each poll reads the pod by id (the only read that
/// carries the mapping), at `poll_interval`, well inside Runpod's per-minute request quota.
///
/// Returns `(host, port)` when the endpoint appears. A pod whose status is `ERROR` never recovers, so the wait
/// fails at once with that status instead of running out `timeout`; a pod that exited or was terminated fails the
/// same way. Otherwise the error names `timeout`.
pub(crate) fn wait_for_ssh_endpoint(
    mut get_pod: impl FnMut(&str) -> anyhow::Result<crate::runpod::Pod>,
    pod_id: &str,
    timeout: Duration,
    poll_interval: Duration,
    clock: &dyn Clock,
) -> anyhow::Result<(String, u16)> {
    let start = clock.monotonic();
    let deadline = start.saturating_add(timeout);
    let mut last_beat = start;
    while clock.monotonic() < deadline {
        match get_pod(pod_id) {
            Ok(cur) => {
                if let Some((h, p)) = cur.ssh_endpoint() {
                    log(format!(
                        "  endpoint up after {}s: {h}:{p}",
                        clock.monotonic().saturating_duration_since(start).as_secs()
                    ));
                    return Ok((h, p));
                }
                if matches!(
                    cur.status,
                    PodStatus::Error | PodStatus::Exited | PodStatus::Terminated
                ) {
                    return Err(anyhow!(
                        "pod {pod_id} is {} after {}s and will not publish an SSH endpoint",
                        cur.status,
                        clock.monotonic().saturating_duration_since(start).as_secs()
                    ));
                }
                if clock.monotonic().saturating_duration_since(last_beat) >= Duration::from_secs(60)
                {
                    log(format!(
                        "  ...still waiting ({}s): status={}, direct SSH endpoint not published yet (image pulling / scheduling)",
                        clock.monotonic().saturating_duration_since(start).as_secs(),
                        cur.status,
                    ));
                    last_beat = clock.monotonic();
                }
            }
            Err(e) => {
                if is_unauthorized(&e) {
                    return Err(Unrecoverable(format!("get_pod {pod_id}: {e:#}")).into());
                }
                log(format!("  get_pod: {e}"));
            }
        }
        let step = if poll_interval.is_zero() {
            Duration::from_millis(10)
        } else {
            poll_interval
        };
        let remaining = deadline.saturating_duration_since(clock.monotonic());
        if remaining.is_zero() {
            break;
        }
        clock.sleep(step.min(remaining));
    }
    Err(anyhow!("no SSH endpoint within {}s", timeout.as_secs()))
}

/// Where a created pod landed: the cloud and the hourly price RunPod reported for it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Placement {
    pub(crate) cloud: CloudType,
    /// USD per hour; `None` when the create response carried no price.
    pub(crate) cost_per_hr: Option<f64>,
}

impl std::fmt::Display for Placement {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.cost_per_hr {
            Some(cost) => write!(f, "{} {cost:.2} per hour", self.cloud),
            None => write!(f, "{} (no price reported)", self.cloud),
        }
    }
}

/// A cloud bills more per hour than `--max-price-per-hour` allows, by the catalog before a create or by the
/// created pod's own price after one. Waiting can fix it (another cloud, or the same one later), so it counts
/// as a capacity miss.
#[derive(Debug, thiserror::Error)]
#[error(
    "price cap: {cloud} bills {price:.2} per hour, over --max-price-per-hour {max} ({})",
    .pod_id.as_ref().map_or_else(|| "catalog price, nothing created".to_string(), |id| format!("pod {id} deleted"))
)]
pub(super) struct OverPriceCap {
    pub(super) cloud: CloudType,
    pub(super) price: f64,
    pub(super) max: f64,
    /// The pod that was created and deleted; `None` when the catalog refused the cloud before any create.
    pub(super) pod_id: Option<String>,
}

/// How often a refused delete of an over-cap pod is tried, with 2 s, 4 s, 8 s between the tries.
pub(super) const OVER_CAP_DELETE_ATTEMPTS: u32 = 4;

/// Delete `pod_id`, retrying with backoff. `false` when the API never confirmed it: the pod may still bill.
pub(super) fn delete_with_backoff<P: PodApi + ?Sized>(
    pods: &P,
    pod_id: &str,
    clock: &dyn Clock,
) -> bool {
    for attempt in 1..=OVER_CAP_DELETE_ATTEMPTS {
        match pods.delete_pod(pod_id) {
            Ok(()) => return true,
            Err(e) => log(format!(
                "  delete of pod {pod_id} failed (try {attempt}): {e}"
            )),
        }
        if attempt < OVER_CAP_DELETE_ATTEMPTS {
            clock.sleep(Duration::from_secs(1 << attempt));
        }
    }
    false
}

/// Try once more to delete every pod an earlier delete failed on; the ones still refusing stay listed.
pub(super) fn retry_strays<P: PodApi + ?Sized>(pods: &P, strays: &mut Vec<String>) {
    strays.retain(|id| match pods.delete_pod(id) {
        Ok(()) => {
            log(format!(
                "  pod {id} deleted after an earlier refused delete"
            ));
            false
        }
        Err(e) => {
            log(format!("  pod {id} is still not deletable: {e}"));
            true
        }
    });
}

/// The hourly price of a freshly created pod. The create response carries it, but when it does not and a cap
/// needs it, one read of the pod does. `None` is "RunPod did not say", never a price. A `401` aborts as
/// [`Unrecoverable`].
pub(super) fn created_pod_price<P: PodApi + ?Sized>(
    pods: &P,
    pod: &Pod,
    capped: bool,
) -> Result<Option<f64>> {
    if pod.cost_per_hr.is_some() || !capped {
        return Ok(pod.cost_per_hr);
    }
    match pods.get_pod(&pod.id) {
        Ok(read) => Ok(read.cost_per_hr),
        Err(e) => {
            if is_unauthorized(&e) {
                return Err(Unrecoverable(format!("get_pod {}: {e:#}", pod.id)).into());
            }
            log(format!("  get_pod {} for its price: {e}", pod.id));
            Ok(None)
        }
    }
}

/// What `--max-price-per-hour` needs besides the config: the catalog (when it could be read), the pods an
/// over-cap delete failed on, and the clock the delete backoff sleeps on.
pub(super) struct PriceCheck<'a> {
    pub(super) catalog: Option<&'a GpuCatalog>,
    pub(super) strays: &'a mut Vec<String>,
    pub(super) clock: &'a dyn Clock,
}

/// How often provisioning asks where an open create intent stands.
pub(super) const INTENT_POLL: Duration = Duration::from_secs(15);

/// Wait until create intent `intent`, of the pod `pod_name`, has an outcome, ticking meanwhile (the tick
/// resolves due intents, and so may the ticker or another process). While the pod list cannot be read the
/// intent stays open, so only `give_up_after` bounds the wait; any exit before the intent resolves (give-up or
/// a tick / database error) warns that `pod_name` may be billing.
pub(super) fn await_intent<P: PodCreate + ?Sized>(
    pods: &P,
    intent: i64,
    pod_name: &str,
    clock: &dyn Clock,
    give_up_after: Option<Duration>,
) -> Result<IntentOutcome> {
    let cannot_follow = |e: anyhow::Error| -> anyhow::Error {
        let warning = unresolved_create_warning(pod_name);
        log(&warning);
        Unrecoverable(format!(
            "the outcome of create intent i{intent} could not be followed: {e:#}. {warning}"
        ))
        .into()
    };
    loop {
        pods.tick().map_err(cannot_follow)?;
        match pods.intent_outcome(intent).map_err(cannot_follow)? {
            IntentOutcome::Open => {}
            resolved => return Ok(resolved),
        }
        if give_up_after.is_some_and(|limit| clock.elapsed() >= limit) {
            let warning = unresolved_create_warning(pod_name);
            log(&warning);
            return Err(Cancelled(format!(
                "gave up waiting for create intent i{intent}: it stays open and resolves at the next start. {warning}"
            ))
            .into());
        }
        clock.sleep(INTENT_POLL);
    }
}

/// Resolve every open create intent before a command spends anything (design 5.7): a command that went ahead
/// while a pod's fate was unknown could buy a second one beside it. If the wait ends early, every remaining
/// open intent's `may be billing` warning is logged before returning.
pub(super) fn resolve_open_intents<P: PodCreate + ?Sized>(
    db: &Db,
    pods: &P,
    clock: &dyn Clock,
    give_up_after: Option<Duration>,
) -> Result<()> {
    let open = db.open_intents()?;
    if open.is_empty() {
        return Ok(());
    }
    let owner = db.pod_owner_prefix()?;
    for (idx, intent) in open.iter().enumerate() {
        let pod_name = owner.intent_name(intent.id);
        log(format!(
            "create intent i{} of {} is unresolved (pod {pod_name} may exist); waiting for the pod list to \
             resolve it",
            intent.id, intent.plan_id
        ));
        if let Err(e) = await_intent(pods, intent.id, &pod_name, clock, give_up_after) {
            for rest in &open[idx + 1..] {
                log(unresolved_create_warning(&owner.intent_name(rest.id)));
            }
            return Err(e);
        }
    }
    Ok(())
}

/// Send one create and see it through to a known outcome. An ambiguous answer waits for the intent to resolve:
/// the pod it rented is this call's pod, and one that rented nothing is a miss. An earlier unresolved create
/// of the class is waited out before this one is sent. A wait that fails ends provisioning (it is
/// [`Cancelled`] or [`Unrecoverable`], never a capacity miss): going on without the outcome could buy a second
/// pod.
fn rent<P: PodCreate + ?Sized>(
    pods: &P,
    spec: &CreateSpec<'_>,
    clock: &dyn Clock,
    give_up_after: Option<Duration>,
) -> Result<Pod> {
    let wait = |intent: i64| {
        let pod_name = spec.owner.intent_name(intent);
        await_intent(pods, intent, &pod_name, clock, give_up_after)
    };
    loop {
        let error = match pods.create_pod(spec) {
            Ok(pod) => return Ok(pod),
            Err(error) => error,
        };
        match error.downcast_ref::<CreateHold>() {
            None => return Err(error),
            Some(CreateHold::Blocked { intent }) => {
                log(format!("  {error}"));
                wait(*intent)?;
            }
            Some(CreateHold::Ambiguous { intent, .. }) => {
                let intent = *intent;
                log(format!("  {error}"));
                return match wait(intent)? {
                    IntentOutcome::Created {
                        pod_id,
                        price_per_hr,
                    } => Ok(Pod {
                        id: pod_id,
                        name: spec.owner.intent_name(intent),
                        status: PodStatus::Provisioning,
                        ssh: PodSsh::default(),
                        cuda_version: None,
                        cost_per_hr: Some(price_per_hr),
                        created_at: None,
                    }),
                    IntentOutcome::Deleted { pod_id } => Err(anyhow!(
                        "pod {pod_id}, rented by intent i{intent}, is already deleted"
                    )),
                    IntentOutcome::Open | IntentOutcome::Absent | IntentOutcome::Refused => {
                        Err(anyhow!("the create of intent i{intent} rented nothing"))
                    }
                };
            }
        }
    }
}

/// Outcome when every cloud of one GPU candidate failed in [`create_in_first_cloud`].
#[derive(Debug)]
pub(super) struct CloudAttemptFailure {
    pub(super) error: anyhow::Error,
    /// True when at least one cloud failed for a reason waiting can fix (capacity, 403 24h candidate denial,
    /// 429 rate limit, price cap, unresolved create, or transient API failure).
    pub(super) can_wait: bool,
    pub(super) saw_rate_limit: bool,
    pub(super) saw_non_rate_limit_wait: bool,
}

/// Create the pod of one attempt in the first of `cfg.cloud`'s clouds that accepts it, and return it
/// with where it landed. RunPod has no "any cloud" value, so `--cloud all` is this ordered fallback
/// ([`CloudChoice::tiers`]); the error is the last cloud's refusal.
///
/// Under `--max-price-per-hour`: a `catalog` price above the cap refuses the cloud before any create (and a
/// type the catalog says the cloud does not offer is skipped the same way), and a created pod whose own
/// price is above it is deleted as the backstop. Both are that cloud's capacity miss. A pod whose price
/// RunPod never reports is kept: the cap is not enforced on a price nobody knows. A refused delete of an
/// over-cap pod never aborts the run: it goes on `strays`, which the caller keeps deleting.
pub(super) fn create_in_first_cloud<P: PodCreate + ?Sized>(
    pods: &P,
    cfg: &ProvisionCfg,
    env: &HashMap<String, String>,
    gpu: &str,
    checks: &mut PriceCheck<'_>,
) -> std::result::Result<(Pod, Placement), CloudAttemptFailure> {
    let class = gpu_class(cfg.gpu_types);
    let mut last = anyhow!("no cloud to rent from");
    let mut can_wait = false;
    let mut saw_rate_limit = false;
    let mut saw_non_rate_limit_wait = false;
    for &cloud_type in cfg.cloud.tiers() {
        if let (Some(max), Some(catalog)) = (cfg.max_price_per_hour, checks.catalog) {
            match catalog.price(gpu, cloud_type, cfg.gpu_count) {
                CatalogPrice::PerHour(price) if price > max => {
                    let refusal = OverPriceCap {
                        cloud: cloud_type,
                        price,
                        max,
                        pod_id: None,
                    };
                    log(format!("  {gpu} in {cloud_type}: {refusal}"));
                    can_wait = true;
                    saw_non_rate_limit_wait = true;
                    last = refusal.into();
                    continue;
                }
                CatalogPrice::NotOffered => {
                    log(format!("  {gpu} is not offered in {cloud_type}; skipped"));
                    last = anyhow!("{gpu} is not offered in {cloud_type}");
                    continue;
                }
                CatalogPrice::PerHour(_) | CatalogPrice::Unlisted => {}
            }
        }
        let mut attempt_env = env.clone();
        let (deadline_unix, max_age_unix) =
            create_deadman_env(checks.clock.now().as_secs(), cfg.timeout_s, cfg.deadman);
        attempt_env.insert("POOT_DEADLINE_UNIX".to_string(), deadline_unix.to_string());
        attempt_env.insert("POOT_MAX_AGE_UNIX".to_string(), max_age_unix.to_string());
        let min_cuda_str = cfg.min_cuda.map(CudaVersion::major_minor);
        let spec = CreateSpec {
            owner: cfg.owner,
            run_id: cfg.run_id,
            class: &class,
            image: cfg.image,
            gpu_type_id: gpu,
            cloud_type,
            gpu_count: cfg.gpu_count,
            container_disk_gb: cfg.container_disk_gb,
            ports: &["22/tcp"],
            env: &attempt_env,
            network_volume_id: cfg.network_volume_id,
            data_center_ids: cfg.data_center_ids,
            min_cuda_version: min_cuda_str.as_deref(),
        };
        match rent(pods, &spec, checks.clock, cfg.give_up_after) {
            // A wait for an unresolved create ended without its outcome, or a request/key/account/halt refusal
            // means no other cloud or GPU can succeed: stop immediately.
            Err(e) if is_immediate_fatal(&e) => {
                let fatal = if ends_provisioning(&e) {
                    e
                } else {
                    Unrecoverable(format!("{e:#}")).into()
                };
                return Err(CloudAttemptFailure {
                    error: fatal,
                    can_wait: false,
                    saw_rate_limit: false,
                    saw_non_rate_limit_wait: false,
                });
            }
            Ok(pod) => {
                let cost_per_hr =
                    match created_pod_price(pods, &pod, cfg.max_price_per_hour.is_some()) {
                        Ok(price) => price,
                        Err(fatal) => {
                            let _ = delete_pod_confirmed(pods, &pod.id);
                            return Err(CloudAttemptFailure {
                                error: fatal,
                                can_wait: false,
                                saw_rate_limit: false,
                                saw_non_rate_limit_wait: false,
                            });
                        }
                    };
                let placement = Placement {
                    cloud: cloud_type,
                    cost_per_hr,
                };
                log(format!("  pod {} created: {placement}", pod.id));
                let (Some(max), Some(price)) = (cfg.max_price_per_hour, placement.cost_per_hr)
                else {
                    return Ok((pod, placement));
                };
                if price <= max {
                    return Ok((pod, placement));
                }
                let refusal = OverPriceCap {
                    cloud: cloud_type,
                    price,
                    max,
                    pod_id: Some(pod.id.clone()),
                };
                if delete_with_backoff(pods, &pod.id, checks.clock) {
                    log(format!("  {refusal}"));
                } else {
                    log(format!(
                        "  WARNING: over-cap pod {} could not be deleted and may still be billing {price:.2} per hour; \
                         it is named under this state database's prefix, so `reap` removes it, and it is retried here",
                        pod.id
                    ));
                    checks.strays.push(pod.id);
                }
                can_wait = true;
                saw_non_rate_limit_wait = true;
                last = refusal.into();
            }
            Err(e) => {
                log(format!("  create in {cloud_type} failed: {e}"));
                if is_rate_limited(&e) {
                    can_wait = true;
                    saw_rate_limit = true;
                } else if is_capacity_error(&e) {
                    can_wait = true;
                    saw_non_rate_limit_wait = true;
                }
                last = e;
            }
        }
    }
    Err(CloudAttemptFailure {
        error: last,
        can_wait,
        saw_rate_limit,
        saw_non_rate_limit_wait,
    })
}

/// An error no further attempt may follow.
fn ends_provisioning(error: &anyhow::Error) -> bool {
    error.downcast_ref::<Unrecoverable>().is_some() || error.downcast_ref::<Cancelled>().is_some()
}

/// Refusals that apply to the whole account, API key, state database, or request shape: trying another cloud or
/// GPU never escapes them.
fn is_immediate_fatal(error: &anyhow::Error) -> bool {
    if ends_provisioning(error) || is_unauthorized(error) {
        return true;
    }
    if let Some(refusal) = error.downcast_ref::<SpendRefusal>() {
        return matches!(
            refusal,
            SpendRefusal::Halted(_)
                | SpendRefusal::SchemaChanged
                | SpendRefusal::Breaker(_)
                | SpendRefusal::NoPodPrice { .. }
        );
    }
    error
        .downcast_ref::<CreateError>()
        .is_some_and(|ce| matches!(ce.status, 401 | 402 | 413 | 422))
}

/// Can waiting fix this candidate failure? Capacity refusals, 403 (`CandidateDenied`, skipped for 24 h), 429
/// rate limits, unresolved creates that rented nothing, and transient pre-create read errors can; non-capacity
/// 400s and per-candidate `SpendRefusal`s cannot on the same candidate (though another candidate GPU/cloud in
/// the pass is still tried).
pub(super) fn is_capacity_error(error: &anyhow::Error) -> bool {
    if error.downcast_ref::<CandidateDenied>().is_some() || is_rate_limited(error) {
        return true;
    }
    if error.downcast_ref::<SpendRefusal>().is_some() {
        return false;
    }
    error
        .downcast_ref::<CreateError>()
        .is_none_or(|ce| ce.is_capacity() || ce.is_candidate_denied())
}

/// The seconds to wait after the `pass`-th full pass over the GPU types found no capacity: 20 s, then x1.5 per
/// pass, capped at five minutes.
pub(crate) fn capacity_backoff_secs(pass: u32) -> u64 {
    let mut secs = 20.0_f64;
    for _ in 1..pass {
        secs = (secs * 1.5).min(300.0);
    }
    secs.round().min(300.0) as u64
}

/// A little jitter on top of the backoff, up to a tenth of it, so concurrent runs do not retry in step.
#[expect(
    clippy::disallowed_methods,
    reason = "legacy provisioning jitter outside the pool scheduler"
)]
pub(super) fn jittered(base: u64) -> Duration {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::from(d.subsec_nanos()));
    Duration::from_millis(base * 1000 + nanos % (base * 100 + 1))
}

/// A pod that is up: where it landed and its SSH endpoint.
#[derive(Debug)]
pub(crate) struct Provisioned {
    pub(crate) pod_id: String,
    pub(crate) host: String,
    pub(crate) port: u16,
    pub(crate) placement: Placement,
}

/// Provision one GPU pod and return it with its SSH endpoint. It cycles over `cfg.gpu_types` (each tried in
/// `cfg.cloud`'s clouds, cheapest first) and, while the only trouble is capacity (a refusal, or a pod that does
/// not boot in time), waits ([`capacity_backoff_secs`]) and cycles again, for as long as it takes or until
/// `cfg.give_up_after`. A refusal that waiting cannot fix fails at once as [`Unrecoverable`]. A pod that does
/// not boot in time is deleted before the next try. `waiting` is told the pass number whenever it starts
/// waiting.
///
/// It records nothing: the commit that records a create's outcome (the guard's, or the list that adopts the
/// pod) is the one writer of the pod record and of the run's pod, so no crash can leave a rented pod unrecorded.
pub(crate) fn provision_pod<P: PodCreate + ?Sized>(
    pods: &P,
    cfg: &ProvisionCfg,
    env: &HashMap<String, String>,
    waiting: impl Fn(u32),
    clock: &dyn Clock,
) -> Result<Provisioned> {
    let mut strays = Vec::new();
    let result = provision_attempts(pods, cfg, env, waiting, clock, &mut strays);
    retry_strays(pods, &mut strays);
    for id in &strays {
        log(format!(
            "WARNING: pod {id} was over the price cap and RunPod would not delete it: delete it on the RunPod \
             dashboard or with `reap`"
        ));
    }
    result
}

/// The line logged before a capacity wait. It names the price cap when the last miss was one, so a run that
/// sits waiting on `--max-price-per-hour` says so.
pub(super) fn wait_line(
    last: &anyhow::Error,
    gpus: &[&str],
    pause: Duration,
    pass: u32,
    waited: Duration,
) -> String {
    let why = match last.downcast_ref::<OverPriceCap>() {
        Some(cap) => format!("price cap (--max-price-per-hour {})", cap.max),
        None => "capacity".to_string(),
    };
    format!(
        "no {why} for any of {}, waiting {}s (pass {pass}, waiting {} min so far)",
        gpus.join(", "),
        pause.as_secs(),
        waited.as_secs() / 60
    )
}

/// The pass loop of [`provision_pod`]; `strays` collects over-cap pods whose delete was refused.
pub(super) fn provision_attempts<P: PodCreate + ?Sized>(
    pods: &P,
    cfg: &ProvisionCfg,
    env: &HashMap<String, String>,
    waiting: impl Fn(u32),
    clock: &dyn Clock,
    strays: &mut Vec<String>,
) -> Result<Provisioned> {
    // The catalog prices a cloud before anything is created. It only matters under a cap, and a catalog that
    // cannot be read leaves the post-create check to enforce the cap.
    let catalog = match cfg.max_price_per_hour {
        Some(_) => match pods.gpu_catalog() {
            Ok(catalog) => Some(catalog),
            Err(e) => {
                log(format!(
                    "gpu catalog unavailable ({e:#}); the price cap is checked on the created pod only"
                ));
                None
            }
        },
        None => None,
    };
    let gpus: Vec<&str> = cfg
        .gpu_types
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if gpus.is_empty() {
        return Err(Unrecoverable("no gpu types given".into()).into());
    }
    let mut attempt = 0u32;
    let mut capacity_pass = 0u32;
    let mut last = anyhow!("no attempt made");
    for round in 1u32.. {
        let mut pass_can_wait = false;
        let mut pass_rate_limited = false;
        let mut pass_non_rate_limit_wait = false;
        for gpu in &gpus {
            attempt += 1;
            log(format!(
                "provision pass {round}, try {attempt}: {gpu} ({}) image={}",
                cfg.cloud, cfg.image
            ));
            retry_strays(pods, strays);
            pods.tick()?;
            let mut checks = PriceCheck {
                catalog: catalog.as_ref(),
                strays: &mut *strays,
                clock,
            };
            match create_in_first_cloud(pods, cfg, env, gpu, &mut checks) {
                Ok((pod, placement)) => {
                    // What the API says about the pod it just created: logged on every create, and held
                    // against the CUDA floor when there is one.
                    let mut verdict = match pod_cuda_verdict(pods, &pod.id, gpu, cfg.min_cuda) {
                        Ok(verdict) => verdict,
                        Err(e) => {
                            let _ = delete_pod_confirmed(pods, &pod.id);
                            return Err(e);
                        }
                    };
                    if reject_below_floor(pods, &pod.id, &verdict, cfg.min_cuda, clock, &mut last)?
                    {
                        pass_can_wait = true;
                        pass_non_rate_limit_wait = true;
                        continue;
                    }
                    log(format!(
                        "  pod {} created; waiting up to {}s for SSH endpoint (large image - be patient)",
                        pod.id, cfg.timeout_s
                    ));
                    match wait_for_ssh_endpoint(
                        |id| pods.get_pod(id),
                        &pod.id,
                        Duration::from_secs(cfg.timeout_s),
                        cfg.poll_interval,
                        clock,
                    ) {
                        Ok((h, p)) => {
                            // The API reports no CUDA version until a host picks the pod up: ask again now that one has.
                            if matches!(verdict, CudaVerdict::Unknown) {
                                verdict = match pod_cuda_verdict(pods, &pod.id, gpu, cfg.min_cuda) {
                                    Ok(verdict) => verdict,
                                    Err(e) => {
                                        let _ = delete_pod_confirmed(pods, &pod.id);
                                        return Err(e);
                                    }
                                };
                                if reject_below_floor(
                                    pods,
                                    &pod.id,
                                    &verdict,
                                    cfg.min_cuda,
                                    clock,
                                    &mut last,
                                )? {
                                    pass_can_wait = true;
                                    pass_non_rate_limit_wait = true;
                                    continue;
                                }
                            }
                            return Ok(Provisioned {
                                pod_id: pod.id,
                                host: h,
                                port: p,
                                placement,
                            });
                        }
                        Err(e) if ends_provisioning(&e) => {
                            let _ = delete_pod_confirmed(pods, &pod.id);
                            return Err(e);
                        }
                        Err(e) => {
                            pass_can_wait = true;
                            pass_non_rate_limit_wait = true;
                            last = e;
                            log(format!(
                                "  try {attempt} did not boot in time; terminating pod {}",
                                pod.id
                            ));
                            // A pod the API will not delete is still billing: stop here, do not open another.
                            delete_pod_confirmed(pods, &pod.id)?;
                        }
                    }
                }
                Err(failure) if ends_provisioning(&failure.error) => return Err(failure.error),
                Err(failure) => {
                    log(format!("  create failed: {}", failure.error));
                    pass_can_wait |= failure.can_wait;
                    pass_rate_limited |= failure.saw_rate_limit;
                    pass_non_rate_limit_wait |= failure.saw_non_rate_limit_wait;
                    last = failure.error;
                }
            }
        }
        if !pass_can_wait {
            return Err(Unrecoverable(format!("{last}")).into());
        }
        let waited = clock.elapsed();
        if cfg.give_up_after.is_some_and(|limit| waited >= limit) {
            return Err(Cancelled(format!(
                "gave up on capacity after {} min and {round} pass(es) over {}: {last}",
                waited.as_secs() / 60,
                gpus.join(", ")
            ))
            .into());
        }
        if pass_rate_limited && !pass_non_rate_limit_wait {
            log(
                "rate limited (429); retrying after client Retry-After pause without class backoff",
            );
            continue;
        }
        capacity_pass += 1;
        let pause = jittered(capacity_backoff_secs(capacity_pass));
        log(wait_line(&last, &gpus, pause, capacity_pass, waited));
        waiting(capacity_pass);
        clock.sleep(pause);
    }
    unreachable!("the pass loop only ends by returning")
}

pub(super) fn provision<P: PodCreate + ?Sized>(
    rp: &P,
    a: &RunArgs,
    pubkey: &str,
    run_id: &str,
    db: &Db,
    clock: &dyn Clock,
    poll_interval: Duration,
) -> Result<(String, String, u16)> {
    let mut env = HashMap::new();
    env.insert("PUBLIC_KEY".to_string(), pubkey.to_string());
    let min_cuda = cuda_floor(a.min_cuda_version, &a.image);
    // Single optional pin from `run --data-center`; empty means the field stays off the body.
    let data_center_ids: Vec<&str> = a.data_center.as_deref().into_iter().collect();
    // The prefix is minted here, before the first create call, so a pod created and then lost to a
    // crash is still named under a prefix `reap` can find.
    let owner = db.pod_owner_prefix()?;
    let cfg = ProvisionCfg {
        gpu_types: &a.gpu_types,
        gpu_count: 1,
        cloud: a.cloud,
        max_price_per_hour: a.max_price_per_hour,
        image: &a.image,
        container_disk_gb: a.container_disk_gb,
        network_volume_id: a.network_volume_id.as_deref(),
        data_center_ids: &data_center_ids,
        give_up_after: a.give_up_after_min.map(|m| Duration::from_secs(m * 60)),
        timeout_s: a.provision_timeout_s,
        poll_interval,
        owner: &owner,
        run_id,
        min_cuda,
        deadman: DeadmanLimits::default(),
    };
    // The pod's record is `provisioning` (spec 030); run_phases promotes it to `busy`.
    let pod = provision_pod(
        rp,
        &cfg,
        &env,
        |pass| {
            let _ = db.set_status(
                run_id,
                &format!("provisioning (waiting for capacity, pass {pass})"),
            );
        },
        clock,
    )?;
    log(format!(
        "endpoint up: {}:{} (pod {}, {})",
        pod.host, pod.port, pod.pod_id, pod.placement
    ));
    Ok((pod.pod_id, pod.host, pod.port))
}
