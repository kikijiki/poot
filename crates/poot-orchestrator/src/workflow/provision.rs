//! Acquiring a pod: placement, price cap, CUDA floor and capacity retries.

use super::{
    Cancelled, CatalogPrice, Clock, CloudChoice, CloudType, CreateError, CreateSpec, CudaVersion,
    Db, Duration, GpuCatalog, HashMap, ImageLabels, Instant, Pod, PodApi, PodCreate,
    PodOwnerPrefix, PodStatus, RegistryV2Resolver, Result, RunArgs, SpendRefusal, SystemTime,
    UNIX_EPOCH, Unrecoverable, anyhow, delete_pod_confirmed, image_min_cuda, log,
};

/// Provision settings shared by the bench sweep (`run`) and `exec`, both of which call `provision_pod`.
pub(super) struct ProvisionCfg<'a> {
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
    /// The lowest host CUDA version a pod may report, or `None` for no filter (the default). RunPod's
    /// `allowedCudaVersions` enum stops at 13.0, so this is checked on the pod's reported `cudaVersion` after the
    /// create, not sent.
    pub(crate) min_cuda: Option<CudaVersion>,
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
pub(super) fn pod_cuda_verdict<P: PodApi + ?Sized>(
    pods: &P,
    pod_id: &str,
    gpu: &str,
    floor: Option<CudaVersion>,
) -> CudaVerdict {
    let reported = match pods.get_pod(pod_id) {
        Ok(pod) => pod.reported_cuda(),
        Err(e) => {
            log(format!("  get_pod {pod_id}: {e}"));
            None
        }
    };
    log(format!(
        "  pod {pod_id}: {gpu}, CUDA {}",
        reported.as_deref().unwrap_or("not reported yet")
    ));
    let Some(floor) = floor else {
        return CudaVerdict::Fine;
    };
    let Some(text) = reported else {
        return CudaVerdict::Unknown;
    };
    match text.parse::<CudaVersion>() {
        Ok(found) if found >= floor => CudaVerdict::Fine,
        Ok(_) => CudaVerdict::Below(text),
        Err(e) => {
            log(format!("  {e}; the floor {floor} is not checked"));
            CudaVerdict::Unknown
        }
    }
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
pub(super) fn floor_for(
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
) -> anyhow::Result<(String, u16)> {
    let start = Instant::now();
    let deadline = start + timeout;
    let mut last_beat = Instant::now();
    while Instant::now() < deadline {
        std::thread::sleep(poll_interval);
        match get_pod(pod_id) {
            Ok(cur) => {
                if let Some((h, p)) = cur.ssh_endpoint() {
                    log(format!(
                        "  endpoint up after {}s: {h}:{p}",
                        start.elapsed().as_secs()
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
                        start.elapsed().as_secs()
                    ));
                }
                if last_beat.elapsed() >= Duration::from_secs(60) {
                    log(format!(
                        "  ...still waiting ({}s): status={}, direct SSH endpoint not published yet (image pulling / scheduling)",
                        start.elapsed().as_secs(),
                        cur.status,
                    ));
                    last_beat = Instant::now();
                }
            }
            Err(e) => log(format!("  get_pod: {e}")),
        }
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
/// needs it, one read of the pod does. `None` is "RunPod did not say", never a price.
pub(super) fn created_pod_price<P: PodApi + ?Sized>(
    pods: &P,
    pod: &Pod,
    capped: bool,
) -> Option<f64> {
    if pod.cost_per_hr.is_some() || !capped {
        return pod.cost_per_hr;
    }
    match pods.get_pod(&pod.id) {
        Ok(read) => read.cost_per_hr,
        Err(e) => {
            log(format!("  get_pod {} for its price: {e}", pod.id));
            None
        }
    }
}

/// What `--max-price-per-hour` needs besides the config: the catalog (when it could be read), the pods an
/// over-cap delete failed on, and the clock the delete backoff sleeps on.
pub(super) struct PriceCheck<'a> {
    catalog: Option<&'a GpuCatalog>,
    strays: &'a mut Vec<String>,
    clock: &'a dyn Clock,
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
    attempt: u32,
    checks: &mut PriceCheck<'_>,
) -> Result<(Pod, Placement)> {
    let mut last = anyhow!("no cloud to rent from");
    let mut refused_for_good = true;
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
                    refused_for_good = false;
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
        let spec = CreateSpec {
            owner: cfg.owner,
            run_id: cfg.run_id,
            attempt,
            image: cfg.image,
            gpu_type_id: gpu,
            cloud_type,
            gpu_count: cfg.gpu_count,
            container_disk_gb: cfg.container_disk_gb,
            ports: &["22/tcp"],
            env,
            network_volume_id: cfg.network_volume_id,
            data_center_ids: cfg.data_center_ids,
        };
        match pods.create_pod(&spec) {
            Ok(pod) => {
                let placement = Placement {
                    cloud: cloud_type,
                    cost_per_hr: created_pod_price(pods, &pod, cfg.max_price_per_hour.is_some()),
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
                refused_for_good = false;
                last = refusal.into();
            }
            Err(e) => {
                log(format!("  create in {cloud_type} failed: {e}"));
                refused_for_good &= !is_capacity_error(&e);
                last = e;
            }
        }
    }
    if refused_for_good {
        return Err(Unrecoverable(format!("{last}")).into());
    }
    Err(last)
}

/// Can waiting fix this create failure? A refusal that is not a capacity one (bad GPU type, cloud value, auth,
/// image) never can; a transport failure and a capacity refusal can.
pub(super) fn is_capacity_error(error: &anyhow::Error) -> bool {
    if error.downcast_ref::<SpendRefusal>().is_some() {
        return false;
    }
    error
        .downcast_ref::<CreateError>()
        .is_none_or(CreateError::is_capacity)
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
pub(super) fn jittered(base: u64) -> Duration {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::from(d.subsec_nanos()));
    Duration::from_millis(base * 1000 + nanos % (base * 100 + 1))
}

/// Provision one GPU pod and return its SSH endpoint. It cycles over `cfg.gpu_types` (each tried in `cfg.cloud`'s
/// clouds, cheapest first) and, while the only trouble is capacity (a refusal, or a pod that does not boot in time), waits
/// ([`capacity_backoff_secs`]) and cycles again, for as long as it takes or until `cfg.give_up_after`. A refusal
/// that waiting cannot fix fails at once as [`Unrecoverable`]. `on_create` gets the pod id right after creation
/// (before the SSH wait) so callers can persist it and never leak a pod on a crash; a pod that does not boot in
/// time is deleted before the next try. `waiting` is told the pass number whenever it starts waiting.
pub(super) fn provision_pod<P: PodCreate + ?Sized>(
    pods: &P,
    cfg: &ProvisionCfg,
    env: &HashMap<String, String>,
    // Called with (pod_id, gpu_type, placement) right after creation; all are the attempt's actual values.
    on_create: impl Fn(&str, &str, Placement) -> Result<()>,
    waiting: impl Fn(u32),
    clock: &dyn Clock,
) -> Result<(String, String, u16)> {
    let mut strays = Vec::new();
    let result = provision_attempts(pods, cfg, env, on_create, waiting, clock, &mut strays);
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
    on_create: impl Fn(&str, &str, Placement) -> Result<()>,
    waiting: impl Fn(u32),
    clock: &dyn Clock,
    strays: &mut Vec<String>,
) -> Result<(String, String, u16)> {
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
    let mut last = anyhow!("no attempt made");
    for pass in 1u32.. {
        for gpu in &gpus {
            attempt += 1;
            log(format!(
                "provision pass {pass}, try {attempt}: {gpu} ({}) image={}",
                cfg.cloud, cfg.image
            ));
            retry_strays(pods, strays);
            pods.tick()?;
            let mut checks = PriceCheck {
                catalog: catalog.as_ref(),
                strays: &mut *strays,
                clock,
            };
            match create_in_first_cloud(pods, cfg, env, gpu, attempt, &mut checks) {
                Ok((pod, placement)) => {
                    // Hand the id to the caller immediately so a crash cannot leak the pod.
                    on_create(&pod.id, gpu, placement)?;
                    // What the API says about the pod it just created: logged on every create, and held
                    // against the CUDA floor when there is one.
                    let mut verdict = pod_cuda_verdict(pods, &pod.id, gpu, cfg.min_cuda);
                    if reject_below_floor(pods, &pod.id, &verdict, cfg.min_cuda, clock, &mut last)?
                    {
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
                    ) {
                        Ok((h, p)) => {
                            // The API reports no CUDA version until a host picks the pod up: ask again now that one has.
                            if matches!(verdict, CudaVerdict::Unknown) {
                                verdict = pod_cuda_verdict(pods, &pod.id, gpu, cfg.min_cuda);
                                if reject_below_floor(
                                    pods,
                                    &pod.id,
                                    &verdict,
                                    cfg.min_cuda,
                                    clock,
                                    &mut last,
                                )? {
                                    continue;
                                }
                            }
                            return Ok((pod.id, h, p));
                        }
                        Err(e) => {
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
                Err(e) if e.downcast_ref::<Unrecoverable>().is_some() => return Err(e),
                Err(e) => {
                    log(format!("  create failed: {e}"));
                    last = e;
                }
            }
        }
        let waited = clock.elapsed();
        if cfg.give_up_after.is_some_and(|limit| waited >= limit) {
            return Err(Cancelled(format!(
                "gave up on capacity after {} min and {pass} pass(es) over {}: {last}",
                waited.as_secs() / 60,
                gpus.join(", ")
            ))
            .into());
        }
        let pause = jittered(capacity_backoff_secs(pass));
        log(wait_line(&last, &gpus, pause, pass, waited));
        waiting(pass);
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
    };
    // Persist the pod id right away so reap can find it after a crash, and record it in the `pods` table
    // as `provisioning` (spec 030); run_phases promotes it to `busy`.
    provision_pod(
        rp,
        &cfg,
        &env,
        |id, gpu, placement| {
            db.create_pod_record(
                id,
                gpu,
                &placement.cloud.to_string(),
                placement.cost_per_hr,
                &a.image,
            )?;
            db.set_pod(run_id, id, None, None)
        },
        |pass| {
            let _ = db.set_status(
                run_id,
                &format!("provisioning (waiting for capacity, pass {pass})"),
            );
        },
        clock,
    )
}
