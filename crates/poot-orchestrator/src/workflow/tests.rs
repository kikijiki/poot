use super::build::{RUNNER_BIN, build_runner_artifact};
use super::sweep::{gather_and_probe, start_sweep, sweep_command};
use super::*;
use crate::cli::{Cli, Command};
use crate::clock::iso_in_minutes;
use crate::db::NewIntent;
use crate::image_resolve::ImageResolveError;
use crate::runpod::spend::PlanScope;
use crate::runpod::{PodSsh, SshEndpoint};
use clap::Parser as _;
use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;

mod left_runs;
mod orphan_reap;
mod pod_limits;
mod settle_signals;
mod takeover;
mod warm_window;

/// A machine that records what is uploaded to it.
#[derive(Default)]
struct UploadLog(RefCell<Vec<(String, String)>>);

impl Remote for UploadLog {
    fn wait_ssh(&self, _timeout: Duration) -> Result<()> {
        Ok(())
    }

    fn scp_up(&self, local: &str, remote: &str) -> Result<()> {
        self.0.borrow_mut().push((local.into(), remote.into()));
        Ok(())
    }

    fn ssh_until(&self, _cmd: &str, _deadline: Instant) -> Result<ssh::Run, ssh::DeadlineError> {
        unreachable!("syncing the runners runs no command")
    }
}

/// A pod that records what it is sent and told.
#[derive(Default)]
struct TokenPod {
    uploads: RefCell<Vec<(String, String)>>,
    commands: RefCell<Vec<String>>,
}

impl Remote for TokenPod {
    fn wait_ssh(&self, _timeout: Duration) -> Result<()> {
        Ok(())
    }

    fn scp_up(&self, local: &str, remote: &str) -> Result<()> {
        self.uploads
            .borrow_mut()
            .push((local.into(), remote.into()));
        Ok(())
    }

    fn ssh_until(&self, cmd: &str, _deadline: Instant) -> Result<ssh::Run, ssh::DeadlineError> {
        self.commands.borrow_mut().push(cmd.into());
        Ok(ssh::Run {
            code: 0,
            stdout: String::new(),
            stderr: String::new(),
        })
    }
}

/// A Hugging Face that answers every request with `status` and `body`; the origin and the requests it saw.
fn fake_hugging_face(status: &str, body: &str) -> (String, std::sync::mpsc::Receiver<String>) {
    use std::io::Read as _;
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let origin = format!("http://{}", listener.local_addr().unwrap());
    let (seen, requests) = std::sync::mpsc::channel();
    let reply = format!(
        "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut buf = [0u8; 4096];
        let n = stream.read(&mut buf).unwrap();
        seen.send(String::from_utf8_lossy(&buf[..n]).into_owned())
            .unwrap();
        let _ = stream.write_all(reply.as_bytes());
    });
    (origin, requests)
}

fn token_file(name: &str, token: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!("poot-orch-{name}-{}", std::process::id()));
    std::fs::write(&path, format!("{token}\n")).unwrap();
    path
}

/// A token Hugging Face rejects (401) is not sent to the pod, and the log line says so. Mutation: forward
/// without asking `whoami` and the pod gets the stale token ("Forwarded" instead of "Withheld").
#[test]
fn a_token_hugging_face_rejects_is_not_forwarded() {
    let (origin, requests) =
        fake_hugging_face("401 Unauthorized", "{\"error\":\"Invalid credentials\"}");
    let file = token_file("stale", "hf_stale");
    let pod = TokenPod::default();

    let outcome = forward_hf_token(&pod, &file, &hf::Whoami::with_base(origin).unwrap()).unwrap();

    let request = requests.recv().unwrap();
    assert!(request.starts_with("GET /api/whoami-v2 "), "{request}");
    assert!(
        request
            .to_lowercase()
            .contains("authorization: bearer hf_stale"),
        "{request}"
    );
    assert!(
        matches!(outcome, TokenForwarding::Withheld { .. }),
        "{outcome:?}"
    );
    let line = outcome.to_string();
    assert!(
        line.contains("NOT forwarding") && line.contains("HTTP 401"),
        "{line}"
    );
    assert!(pod.uploads.borrow().is_empty(), "{:?}", pod.uploads);
    assert!(pod.commands.borrow().is_empty(), "{:?}", pod.commands);
    std::fs::remove_file(file).unwrap();
}

/// A token Hugging Face vouches for is the file that goes to the pod.
#[test]
fn a_token_hugging_face_vouches_for_is_forwarded() {
    let (origin, _requests) = fake_hugging_face("200 OK", "{\"name\":\"kiki\"}");
    let file = token_file("good", "hf_good");
    let pod = TokenPod::default();

    let outcome = forward_hf_token(&pod, &file, &hf::Whoami::with_base(origin).unwrap()).unwrap();

    assert_eq!(
        outcome,
        TokenForwarding::Forwarded {
            user: "kiki".into()
        }
    );
    assert_eq!(
        *pod.uploads.borrow(),
        [(
            file.display().to_string(),
            "/root/.cache/huggingface/token".to_string()
        )]
    );
    assert_eq!(
        *pod.commands.borrow(),
        ["mkdir -p /root/.cache/huggingface"]
    );
    std::fs::remove_file(file).unwrap();
}

/// A token nobody could check (Hugging Face unreachable) is withheld, not trusted.
#[test]
fn a_token_that_could_not_be_checked_is_not_forwarded() {
    let (origin, _requests) = fake_hugging_face("503 Service Unavailable", "");
    let file = token_file("unchecked", "hf_unchecked");
    let pod = TokenPod::default();

    let outcome = forward_hf_token(&pod, &file, &hf::Whoami::with_base(origin).unwrap()).unwrap();

    assert!(
        matches!(outcome, TokenForwarding::Withheld { .. }),
        "{outcome:?}"
    );
    assert!(pod.uploads.borrow().is_empty());
    std::fs::remove_file(file).unwrap();
}

#[test]
fn python_runner_sync_uploads_helper_modules_beside_run_py() {
    let bench = repo_root().unwrap().join("benchmarks");
    let pod = UploadLog::default();
    sync_python_runners(&pod, &bench).unwrap();
    let uploaded = pod.0.borrow();
    let to_vllm: Vec<&str> = uploaded
        .iter()
        .filter(|(_, remote)| remote == "/opt/benchmarks/runners/vllm/")
        .map(|(local, _)| local.rsplit('/').next().unwrap())
        .collect();
    assert!(to_vllm.contains(&"run.py"), "{to_vllm:?}");
    assert!(to_vllm.contains(&"stream_itl.py"), "{to_vllm:?}");
    for runner in ["llamacpp", "torch"] {
        let dir = format!("/opt/benchmarks/runners/{runner}/");
        assert!(
            uploaded
                .iter()
                .any(|(local, remote)| *remote == dir && local.ends_with("/run.py")),
            "{runner} run.py not uploaded"
        );
    }
    assert!(
        uploaded
            .iter()
            .all(|(local, _)| !local.contains("__pycache__") && !local.contains("/tests/")),
        "{uploaded:?}"
    );
}

fn exec_run(id: &str) -> Run {
    Run {
        id: id.into(),
        kind: "exec".into(),
        git_ref: "abc".into(),
        scenario: "--test".into(),
        repeats: 1,
        models: vec![],
        gpu_types: "NVIDIA L40S".into(),
        image: "img".into(),
        status: "running".into(),
        pod_id: None,
    }
}

/// A non-local owner identity: liveness cannot prove it dead, so normal reap must keep it
/// protected (mirrors the db.rs unknown-owner fixtures without reaching into /proc).
fn foreign_owner(pid: i64) -> ExecOwner {
    ExecOwner {
        hostname: "host-elsewhere".into(),
        pid,
        boot_id: "boot-elsewhere".into(),
        start_ticks: format!("{pid}00"),
        pid_ns: "pid:[host-elsewhere]".into(),
    }
}

/// `finalize_stale_claims` keeps an exec whose owner cannot be proven dead, and `force`
/// (`reap --all`) aborts it.
#[test]
fn finalize_stale_claims_keeps_an_unprovable_exec_owner_and_force_aborts_it() {
    let db = Db::open(":memory:").unwrap();
    db.create_run_with_owner(&exec_run("exec-foreign"), Some(&foreign_owner(111)))
        .unwrap();

    let report = finalize_stale_claims(&db, false).unwrap();
    assert_eq!((report.aborted, report.kept_unknown), (0, 1));
    assert_eq!(
        db.run_status("exec-foreign").unwrap().as_deref(),
        Some("running")
    );

    let forced = finalize_stale_claims(&db, true).unwrap();
    assert_eq!(forced.aborted, 1);
    assert_eq!(
        db.run_status("exec-foreign").unwrap().as_deref(),
        Some("aborted")
    );
}

/// A fake RunPod: a list of live pods, and a switch that makes every delete fail.
#[derive(Default)]
struct FakePods {
    /// (id, name, has an SSH endpoint)
    cloud: RefCell<Vec<(String, String, bool)>>,
    refuse_delete: Cell<bool>,
    /// Refuse this many delete calls, then accept.
    refuse_next_deletes: Cell<u32>,
    /// Makes `list_pods` fail the way an outage or a revoked key does.
    refuse_list: Cell<bool>,
    created: Cell<u32>,
    /// The image each create call asked for, in order.
    images: RefCell<Vec<String>>,
    /// The REST body of every create call, in order: what RunPod would have been sent.
    bodies: RefCell<Vec<serde_json::Value>>,
    /// Makes every SECURE create fail the way RunPod does when that cloud has no capacity.
    refuse_secure: Cell<bool>,
    /// Refuse this many create calls (whatever the cloud) with a capacity error, then accept.
    refuse_creates: Cell<u32>,
    /// Refuse every create call with this HTTP status and body.
    refuse_with: RefCell<Option<(u16, String)>>,
    /// Refuse every SECURE create call with this HTTP status and body (COMMUNITY is unaffected).
    refuse_secure_with: RefCell<Option<(u16, String)>>,
    /// Refuse every COMMUNITY create call with this HTTP status and body (SECURE is unaffected).
    refuse_community_with: RefCell<Option<(u16, String)>>,
    creates: Cell<u32>,
    /// The hourly price a SECURE / COMMUNITY pod reports on create (`None`: no price reported).
    secure_cost: Cell<Option<f64>>,
    community_cost: Cell<Option<f64>>,
    /// What a read of a pod reports as its price (the create response may omit it).
    read_cost: Cell<Option<f64>>,
    /// The GPU catalog `gpu_catalog` answers with; `None` makes the call fail.
    catalog: RefCell<Option<GpuCatalog>>,
    catalog_reads: Cell<u32>,
    /// The CUDA version the API reports for each pod created next, in order (`None`: not reported yet). A
    /// pod created with none queued reports nothing.
    next_cuda: RefCell<std::collections::VecDeque<Option<String>>>,
    /// The version reported for each pod created so far.
    reported_cuda: RefCell<HashMap<String, String>>,
    /// Ids of the pods deleted, in order.
    deleted: RefCell<Vec<String>>,
    /// For the pods created next: a version the API only reports from the third read of the pod on (it has no
    /// host at first), in order; consumed together with `next_cuda`.
    late_cuda: RefCell<std::collections::VecDeque<Option<String>>>,
    late_reported: RefCell<HashMap<String, String>>,
    reads: RefCell<HashMap<String, u32>>,
    /// Fail this many reads of a pod, whichever it is, the way an API error does, then answer.
    refuse_next_reads: Cell<u32>,
    /// The status a read reports for these pods; any other reads as running.
    statuses: RefCell<HashMap<String, PodStatus>>,
    /// A pod seeded without an SSH endpoint publishes it from this read of the pod on.
    publishes_ssh_at_read: Cell<Option<u32>>,
}

impl FakePods {
    fn refusing_deletes() -> Self {
        let pods = Self::default();
        pods.refuse_delete.set(true);
        pods
    }

    fn seed(&self, id: &str, name: &str, ssh: bool) {
        self.cloud.borrow_mut().push((id.into(), name.into(), ssh));
    }

    fn ids(&self) -> Vec<String> {
        self.cloud.borrow().iter().map(|p| p.0.clone()).collect()
    }

    fn to_pod((id, name, ssh): &(String, String, bool)) -> Pod {
        Pod {
            id: id.clone(),
            name: name.clone(),
            status: PodStatus::Running,
            ssh: PodSsh {
                direct: ssh.then(|| SshEndpoint {
                    host: "1.2.3.4".to_string(),
                    port: 40022,
                }),
            },
            cuda_version: None,
            cost_per_hr: None,
            created_at: None,
        }
    }
}

impl PodApi for FakePods {
    fn get_pod(&self, id: &str) -> Result<Pod> {
        let reads = {
            let mut reads = self.reads.borrow_mut();
            let n = reads.entry(id.to_string()).or_default();
            *n += 1;
            *n
        };
        if self.refuse_next_reads.get() > 0 {
            self.refuse_next_reads.set(self.refuse_next_reads.get() - 1);
            return Err(anyhow!("get_pod {id} failed (502): bad gateway"));
        }
        self.cloud
            .borrow()
            .iter()
            .find(|p| p.0 == id)
            .map(|entry| Pod {
                status: self
                    .statuses
                    .borrow()
                    .get(id)
                    .copied()
                    .unwrap_or(PodStatus::Running),
                cost_per_hr: self.read_cost.get(),
                cuda_version: self.reported_cuda.borrow().get(id).cloned().or_else(|| {
                    (reads >= 3)
                        .then(|| self.late_reported.borrow().get(id).cloned())
                        .flatten()
                }),
                ..Self::to_pod(&(
                    entry.0.clone(),
                    entry.1.clone(),
                    entry.2
                        || self
                            .publishes_ssh_at_read
                            .get()
                            .is_some_and(|at| reads >= at),
                ))
            })
            .ok_or_else(|| PodNotFound(id.to_string()).into())
    }

    fn list_pods(&self) -> Result<Vec<Pod>> {
        if self.refuse_list.get() {
            return Err(anyhow!("list_pods failed (503): unavailable"));
        }
        Ok(self.cloud.borrow().iter().map(Self::to_pod).collect())
    }

    fn gpu_catalog(&self) -> Result<GpuCatalog> {
        self.catalog_reads.set(self.catalog_reads.get() + 1);
        self.catalog
            .borrow()
            .clone()
            .ok_or_else(|| anyhow!("catalog unreachable"))
    }

    fn delete_pod(&self, id: &str) -> Result<()> {
        if self.refuse_delete.get() || self.refuse_next_deletes.get() > 0 {
            self.refuse_next_deletes
                .set(self.refuse_next_deletes.get().saturating_sub(1));
            return Err(anyhow!("delete_pod {id} failed (500): refused"));
        }
        self.cloud.borrow_mut().retain(|p| p.0 != id);
        self.deleted.borrow_mut().push(id.to_string());
        Ok(())
    }
}

impl PodCreate for FakePods {
    fn create_pod(&self, spec: &CreateSpec<'_>) -> Result<Pod> {
        let n = self.created.get() + 1;
        self.created.set(n);
        let name = spec.owner.intent_name(i64::from(n));
        self.images.borrow_mut().push(spec.image.to_string());
        self.bodies
            .borrow_mut()
            .push(crate::runpod::create_pod_body(spec, &name));
        self.creates.set(self.creates.get() + 1);
        if let Some((status, body)) = self.refuse_with.borrow().clone() {
            return Err(CreateError { status, body }.into());
        }
        if spec.cloud_type == CloudType::Secure
            && let Some((status, body)) = self.refuse_secure_with.borrow().clone()
        {
            return Err(CreateError { status, body }.into());
        }
        if spec.cloud_type == CloudType::Community
            && let Some((status, body)) = self.refuse_community_with.borrow().clone()
        {
            return Err(CreateError { status, body }.into());
        }
        if self.refuse_creates.get() > 0 {
            self.refuse_creates.set(self.refuse_creates.get() - 1);
            return Err(CreateError {
                status: 400,
                body: NO_CAPACITY.into(),
            }
            .into());
        }
        if self.refuse_secure.get() && spec.cloud_type == CloudType::Secure {
            return Err(CreateError {
                status: 400,
                body: format!("no SECURE capacity: {NO_CAPACITY}"),
            }
            .into());
        }
        let entry = (format!("fake-pod-{n}"), name, true);
        let pod = Pod {
            cost_per_hr: match spec.cloud_type {
                CloudType::Secure => self.secure_cost.get(),
                CloudType::Community => self.community_cost.get(),
            },
            ..Self::to_pod(&entry)
        };
        if let Some(Some(version)) = self.next_cuda.borrow_mut().pop_front() {
            self.reported_cuda
                .borrow_mut()
                .insert(entry.0.clone(), version);
        }
        if let Some(Some(version)) = self.late_cuda.borrow_mut().pop_front() {
            self.late_reported
                .borrow_mut()
                .insert(entry.0.clone(), version);
        }
        self.cloud.borrow_mut().push(entry);
        Ok(pod)
    }
    fn tick(&self) -> Result<()> {
        Ok(())
    }
    fn intent_outcome(&self, _intent: i64) -> Result<IntentOutcome> {
        unimplemented!("the fake makes no create intents")
    }
    fn claim_admission(&self) -> ClaimAdmission<'_> {
        unbudgeted()
    }
}

/// The admission of a fake, which budgets nothing: every claim the database accepts goes through. The guard's own
/// admission is tested against the Runpod mock (`pod_limits`).
fn unbudgeted<'a>() -> ClaimAdmission<'a> {
    Box::new(|_| Ok(Ok(Box::new(|| {}))))
}

/// [`FakePods`] that records its creates in a state database the way the guard does: an intent before the
/// create, closed by `intent_created`, which writes the ledger row, the pod record and the run's pod. For a
/// test of what a command does with those records.
struct Recorded<'a> {
    pods: &'a FakePods,
    db: &'a Db,
}

impl PodApi for Recorded<'_> {
    fn get_pod(&self, id: &str) -> Result<Pod> {
        self.pods.get_pod(id)
    }
    fn list_pods(&self) -> Result<Vec<Pod>> {
        self.pods.list_pods()
    }
    fn gpu_catalog(&self) -> Result<GpuCatalog> {
        self.pods.gpu_catalog()
    }
    fn delete_pod(&self, id: &str) -> Result<()> {
        self.pods.delete_pod(id)?;
        self.db.pod_confirmed_deleted(id, now_secs())
    }
}

impl PodCreate for Recorded<'_> {
    fn create_pod(&self, spec: &CreateSpec<'_>) -> Result<Pod> {
        let cloud = spec.cloud_type.to_string();
        let at = now_secs();
        let intent = self.db.insert_intent(
            &NewIntent {
                plan_id: spec.run_id,
                class: spec.class,
                gpu: spec.gpu_type_id,
                cloud: &cloud,
                rate: 1.0,
                // A pod held for 1000 h: longer than any timer a test arms on it.
                expires_at: at + 1_000 * 3600,
            },
            at,
        )?;
        match self.pods.create_pod(spec) {
            Ok(pod) => {
                let price = pod.cost_per_hr.expect("the guard keeps only priced pods");
                self.db.intent_created(intent, &pod.id, price, now_secs())?;
                Ok(pod)
            }
            Err(e) => {
                self.db.intent_refused(intent, now_secs())?;
                Err(e)
            }
        }
    }
    fn tick(&self) -> Result<()> {
        self.pods.tick()
    }
    fn intent_outcome(&self, intent: i64) -> Result<IntentOutcome> {
        self.pods.intent_outcome(intent)
    }
    fn claim_admission(&self) -> ClaimAdmission<'_> {
        self.pods.claim_admission()
    }
}

/// How Runpod's 400 says no machine matches.
const NO_CAPACITY: &str =
    "Bad Request: There are no longer any instances available with the requested specifications.";

/// A scratch directory and, inside it, an empty `results` directory. Failed sets live beside `results`
/// (`gather::failed_dir`), so keeping `results` one level down keeps them out of the shared temp dir, where a
/// run's leftovers would make the next run see repeats as present.
fn scratch_results(tag: &str) -> (PathBuf, PathBuf) {
    let root = unique_temp_dir(tag);
    let results = root.join("results");
    std::fs::create_dir_all(&results).unwrap();
    (root, results)
}

#[expect(
    clippy::disallowed_methods,
    reason = "legacy test helper creates unique temp dir name with SystemTime"
)]
fn unique_temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "poot-orch-{tag}-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn provision_cfg<'a>(owner: &'a PodOwnerPrefix, run_id: &'a str) -> ProvisionCfg<'a> {
    ProvisionCfg {
        gpu_types: "NVIDIA L40S",
        gpu_count: 1,
        cloud: CloudChoice::Secure,
        max_price_per_hour: None,
        image: "img",
        container_disk_gb: 10,
        network_volume_id: None,
        data_center_ids: &[],
        give_up_after: None,
        timeout_s: 1,
        poll_interval: Duration::ZERO,
        owner,
        run_id,
        min_cuda: None,
        deadman: DeadmanLimits::default(),
    }
}

fn sweep_run(id: &str, status: &str, pod_id: Option<&str>) -> Run {
    Run {
        id: id.into(),
        kind: "sweep".into(),
        git_ref: "HEAD=abc".into(),
        scenario: "decode-curve".into(),
        repeats: 1,
        models: vec![],
        gpu_types: "NVIDIA L40S".into(),
        image: "img".into(),
        status: status.into(),
        pod_id: pod_id.map(String::from),
    }
}

const OLD_CREATED: &str = "2026-01-01T00:00:00Z";
const OLD_UPDATED: &str = "2026-01-02T00:00:00Z";

/// A pod record old enough to be past the listing grace, in `status`, with known timestamps.
fn aged_pod(db: &Db, id: &str, status: &str) {
    db.create_pod_record(id, "RTX 3090", "COMMUNITY", Some(0.22), "img")
        .unwrap();
    db.set_pod_status(id, status).unwrap();
    db.set_pod_times(id, OLD_CREATED, OLD_UPDATED).unwrap();
}

fn pod_status(db: &Db, id: &str) -> String {
    db.pod_record(id).unwrap().unwrap().status
}

/// POOT-1638 (a): a failed list marks nothing and is an error. Mutation: treat the failure as an empty list
/// (`unwrap_or_default()` on the list) and every live pod is recorded terminated.
#[test]
fn reconcile_with_a_failed_list_marks_nothing() {
    let db = Db::open(":memory:").unwrap();
    aged_pod(&db, "p1", "busy");
    let cloud = FakePods::default();
    cloud.refuse_list.set(true);
    let err = reconcile(&db, &cloud).unwrap_err();
    assert!(format!("{err:#}").contains("503"), "{err:#}");
    assert_eq!(pod_status(&db, "p1"), "busy");
}

/// POOT-1638 (b): a pod too young to be listed is kept. Mutation: drop the grace check and the young pod is
/// recorded terminated.
#[test]
fn reconcile_keeps_a_pod_too_young_to_be_listed() {
    let db = Db::open(":memory:").unwrap();
    db.create_pod_record("young", "RTX 3090", "COMMUNITY", None, "img")
        .unwrap();
    aged_pod(&db, "old", "provisioning");
    let report = reconcile(&db, &FakePods::default()).unwrap();
    assert_eq!(report.pods_gone, vec!["old".to_string()]);
    assert_eq!(pod_status(&db, "young"), "provisioning");
    assert_eq!(pod_status(&db, "old"), "terminated");
}

/// POOT-1638 (c): a pod RunPod still lists, with no warm window over, is never touched.
/// Mutation: invert the `listed.contains` test and the listed pod is recorded terminated.
#[test]
fn reconcile_never_touches_a_pod_runpod_still_lists() {
    let db = Db::open(":memory:").unwrap();
    aged_pod(&db, "listed", "busy");
    aged_pod(&db, "gone", "busy");
    let cloud = FakePods::default();
    cloud.seed("listed", "poot-orch-x", true);
    let report = reconcile(&db, &cloud).unwrap();
    assert_eq!(report.pods_gone, vec!["gone".to_string()]);
    assert_eq!(pod_status(&db, "listed"), "busy");
    assert_eq!(cloud.ids(), vec!["listed".to_string()]);
    assert!(cloud.deleted.borrow().is_empty());
}

/// The production create path is the guard: `provision_pod` over a [`SpendGuard`] with a halt latched stops at
/// once as an unrecoverable refusal (not a capacity wait) and no create reaches Runpod. Mutation: drop the
/// latch check in `SpendGuard::create_pod` and a pod is created.
#[test]
fn provisioning_through_the_guard_stops_on_a_latched_halt() {
    let mock = crate::runpod::mock::Mock::start();
    let db = Db::open(":memory:").unwrap();
    db.latch_halt(crate::db::HaltKind::Drain, "test", now_secs())
        .unwrap();
    let guard = SpendGuard::new(
        RunPod::with_base("key".into(), mock.base.clone()).unwrap(),
        &db,
        run_args(&[])
            .spend
            .policy(None, Duration::from_secs(3600))
            .unwrap(),
        SpendLimits::STANDARD,
        now_secs,
    );
    let owner = db.pod_owner_prefix().unwrap();
    let mut cfg = provision_cfg(&owner, "run-1");
    cfg.gpu_types = "NVIDIA GeForce RTX 3090";
    let error =
        provision_pod(&guard, &cfg, &HashMap::new(), |_| {}, &FakeClock::default()).unwrap_err();
    assert!(error.downcast_ref::<Unrecoverable>().is_some(), "{error:#}");
    assert!(
        format!("{error:#}").contains("spend halt latched"),
        "{error:#}"
    );
    assert_eq!(mock.count("POST /v2/pods"), 0);
}

/// `cmd_exec` and `cmd_run` both get their guard from `spend_session`, which starts the ticker with it: a
/// session that has run for a few intervals has read the account's limits on the mock. Mutation: give the
/// ticker an hour-long interval (or drop its start) and no limits read ever arrives.
#[test]
fn a_spend_session_starts_its_ticker() {
    let mock = crate::runpod::mock::Mock::start();
    let path = std::env::temp_dir().join(format!("poot-session-{}.db", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let path = path.to_string_lossy().into_owned();
    let db = Db::open(&path).unwrap();
    let policy = run_args(&[])
        .spend
        .policy(None, Duration::from_secs(3600))
        .unwrap();
    let (guard, ticker) = spend_session(
        &db,
        &path,
        RunPod::with_base("key".into(), mock.base.clone()).unwrap(),
        policy,
        SpendLimits::STANDARD,
        SessionPlan::Bound("run-session"),
        Duration::from_millis(10),
    )
    .unwrap();
    assert_eq!(
        *guard.shared_plan().lock().unwrap(),
        PlanScope::Bound("run-session".to_string())
    );
    for _ in 0..500 {
        if mock.count("GET /v2/account/limits") > 0 {
            break;
        }
        #[expect(
            clippy::disallowed_methods,
            reason = "legacy background ticker test polls real thread"
        )]
        std::thread::sleep(Duration::from_millis(10));
    }
    drop(ticker);
    assert!(
        mock.count("GET /v2/account/limits") > 0,
        "the session's ticker never read the account limits"
    );
}

/// The wall clock the spend guard reads and the provisioning clock, one time: a provisioning wait is time
/// passing for the guard.
struct WallClock {
    now: std::rc::Rc<Cell<i64>>,
    started: i64,
}

impl WallClock {
    fn start() -> WallClock {
        WallClock::starting_at(now_secs())
    }

    fn starting_at(started: i64) -> WallClock {
        WallClock {
            now: std::rc::Rc::new(Cell::new(started)),
            started,
        }
    }

    fn guard<'a>(&self, mock: &crate::runpod::mock::Mock, db: &'a Db) -> SpendGuard<'a> {
        let now = std::rc::Rc::clone(&self.now);
        SpendGuard::new(
            RunPod::with_base("key".into(), mock.base.clone()).unwrap(),
            db,
            run_args(&[])
                .spend
                .policy(None, Duration::from_secs(3600))
                .unwrap(),
            SpendLimits::STANDARD,
            move || now.get(),
        )
    }
}

impl Clock for WallClock {
    fn now(&self) -> crate::clock::Timestamp {
        crate::clock::Timestamp::from_secs(self.now.get())
    }
    fn monotonic(&self) -> crate::clock::Tick {
        crate::clock::Tick::from_secs((self.now.get() - self.started).unsigned_abs())
    }
    fn sleep_until(&self, target: crate::clock::Tick) {
        assert!(self.elapsed() < Duration::from_secs(3600), "runaway wait");
        let delta_ms = target
            .saturating_duration_since(self.monotonic())
            .as_millis();
        if delta_ms > 0 {
            let delta = delta_ms.div_ceil(1000) as i64;
            self.now.set(self.now.get() + delta);
        }
    }
}

/// The arguments of a `run` that rents one 3090 without asking a registry for a CUDA floor.
fn run_args_3090(extra: &[&str]) -> RunArgs {
    let mut argv = vec![
        "--gpu-types",
        "NVIDIA GeForce RTX 3090",
        "--min-cuda-version",
        "12.0",
    ];
    argv.extend_from_slice(extra);
    run_args(&argv)
}

/// The pod record's only writer is the commit that records the create's outcome, so a sweep's record keeps the
/// time of the POST (here an hour before this test's own clock). Mutation: write the record again once the
/// create returns and its `created_at` is the time of that second write.
#[test]
fn a_sweeps_pod_record_keeps_the_time_of_its_create() {
    let mock = crate::runpod::mock::Mock::start();
    mock.state.lock().unwrap().rented = Some(Vec::new());
    let db = Db::open(":memory:").unwrap();
    let args = run_args_3090(&[]);
    stored_sweep(&db, "run-1", &args, &[], &live_owner(), None);
    let clock = WallClock::starting_at(now_secs() - 3600);
    let guard = clock.guard(&mock, &db);

    let (pod_id, _, _) = provision(
        &guard,
        &args,
        "ssh-ed25519 AAAA",
        "run-1",
        &db,
        &clock,
        Duration::ZERO,
    )
    .unwrap();

    let record = db.pod_record(&pod_id).unwrap().unwrap();
    assert_eq!(record.created_at, iso_from_secs(clock.started));
    assert_eq!(record.status, "provisioning");
    assert_eq!(db.pod_id_for_run("run-1").unwrap(), Some(pod_id));
}

/// The same for `exec`.
#[test]
fn an_execs_pod_record_keeps_the_time_of_its_create() {
    let mock = crate::runpod::mock::Mock::start();
    mock.state.lock().unwrap().rented = Some(Vec::new());
    let db = Db::open(":memory:").unwrap();
    let clock = WallClock::starting_at(now_secs() - 3600);
    let guard = clock.guard(&mock, &db);

    let pod = acquire_exec_pod(
        &db,
        &guard,
        &MockRegistry::resolving_to(DIGEST),
        &exec_args_with(&[
            "--cmd",
            "true",
            "--gpu-types",
            "NVIDIA GeForce RTX 3090",
            "--min-cuda-version",
            "12.0",
        ]),
        "exec-1",
        &no_warm_probe(),
        &HashMap::new(),
        Duration::ZERO,
    )
    .unwrap();

    let record = db.pod_record(&pod.pod_id).unwrap().unwrap();
    assert_eq!(record.created_at, iso_from_secs(clock.started));
    assert_eq!(record.status, "busy");
    assert_eq!(record.current_run.as_deref(), Some("exec-1"));
}

/// A provisioning clock during whose first wait a human types `halt --now`.
struct HaltedWhileWaiting<'a> {
    wall: &'a WallClock,
    db: &'a Db,
}

impl Clock for HaltedWhileWaiting<'_> {
    fn now(&self) -> crate::clock::Timestamp {
        self.wall.now()
    }
    fn monotonic(&self) -> crate::clock::Tick {
        self.wall.monotonic()
    }
    fn sleep_until(&self, target: crate::clock::Tick) {
        self.db
            .latch_halt(crate::db::HaltKind::Now, "test", self.wall.now.get())
            .unwrap();
        self.wall.sleep_until(target);
    }
}

/// The tick that adopts a pod may delete it in the same step (a `halt --now`, a hard stop, the maximum age).
/// Provisioning treats that pod as gone: it never waits for its endpoint, and its record stays `terminated`.
/// Mutation: report the adopted pod as live whatever the ledger says and it is polled until the provision
/// timeout.
#[test]
fn an_adopted_pod_that_was_already_deleted_is_not_waited_for() {
    let mock = rents_but_answers(&[(500, "boom")]);
    let db = Db::open(":memory:").unwrap();
    let args = run_args_3090(&["--provision-timeout-s", "1"]);
    stored_sweep(&db, "run-1", &args, &[], &live_owner(), None);
    let wall = WallClock::start();
    let guard = wall.guard(&mock, &db);
    let clock = HaltedWhileWaiting {
        wall: &wall,
        db: &db,
    };

    let error = provision(
        &guard,
        &args,
        "ssh-ed25519 AAAA",
        "run-1",
        &db,
        &clock,
        Duration::ZERO,
    )
    .unwrap_err();

    assert!(
        format!("{error:#}").contains("spend halt latched"),
        "{error:#}"
    );
    assert_eq!(
        mock.count("GET /v2/pods/pod-1"),
        0,
        "the deleted pod was never asked for"
    );
    assert_eq!(mock.count("DELETE /v2/pods/pod-1"), 1);
    assert_eq!(pod_status(&db, "pod-1"), "terminated");
    assert_eq!(mock.count("POST /v2/pods"), 1);
}

/// A mock whose creates rent a pod even when the answer is lost, and a 3090 provision over the real guard.
fn rents_but_answers(answers: &[(u16, &str)]) -> crate::runpod::mock::Mock {
    let mock = crate::runpod::mock::Mock::start();
    {
        let mut state = mock.state.lock().unwrap();
        state.rented = Some(Vec::new());
        state.next_creates = answers
            .iter()
            .map(|(status, detail)| {
                (
                    *status,
                    format!(r#"{{"title":"t","status":{status},"detail":"{detail}"}}"#),
                )
            })
            .collect();
    }
    mock
}

fn cfg_3090<'a>(owner: &'a PodOwnerPrefix, run_id: &'a str) -> ProvisionCfg<'a> {
    ProvisionCfg {
        gpu_types: "NVIDIA GeForce RTX 3090",
        cloud: CloudChoice::All,
        ..provision_cfg(owner, run_id)
    }
}

/// SC-006, end to end through the production provision loop: Runpod answers 500 "no instances" and rents the
/// pod anyway (witnessed 2026-10-04). No second create is sent; the loop waits for the list that resolves
/// the intent and takes that pod, so exactly one pod exists. Mutation: classify 5xx as capacity again (`500`
/// in `refused_for_certain` and `status >= 500` in `is_capacity`) and the SECURE create rents a second pod.
#[test]
fn an_ambiguous_create_is_adopted_and_no_second_pod_is_bought() {
    let mock = rents_but_answers(&[(
        500,
        "There are no longer any instances available with the requested specifications.",
    )]);
    let db = Db::open(":memory:").unwrap();
    db.create_run(&exec_run("exec-1")).unwrap();
    let clock = WallClock::start();
    let guard = clock.guard(&mock, &db);
    let owner = db.pod_owner_prefix().unwrap();

    let pod = provision_pod(
        &guard,
        &cfg_3090(&owner, "exec-1"),
        &HashMap::new(),
        |_| {},
        &clock,
    )
    .unwrap();

    assert_eq!(mock.rented().len(), 1, "exactly one pod exists");
    assert_eq!(mock.count("POST /v2/pods"), 1);
    assert_eq!(
        (pod.pod_id.as_str(), pod.host.as_str()),
        ("pod-1", "1.2.3.4")
    );
    assert_eq!(
        pod.placement,
        Placement {
            cloud: CloudType::Community,
            cost_per_hr: Some(0.25)
        }
    );
    assert!(
        clock.elapsed() >= Duration::from_secs(120),
        "no list before twice the listing grace judges the create: {:?}",
        clock.elapsed()
    );
    assert!(db.open_intents().unwrap().is_empty());
    assert_eq!(
        db.pod_id_for_run("exec-1").unwrap().as_deref(),
        Some("pod-1")
    );
}

/// An ambiguous create that rented nothing costs one wait: two lists without it, then the next cloud is tried.
#[test]
fn an_ambiguous_create_that_rented_nothing_lets_provisioning_go_on() {
    let mock = crate::runpod::mock::Mock::start();
    mock.state
        .lock()
        .unwrap()
        .next_creates
        .push_back((502, "bad gateway".into()));
    let db = Db::open(":memory:").unwrap();
    let clock = WallClock::start();
    let guard = clock.guard(&mock, &db);
    let owner = db.pod_owner_prefix().unwrap();
    let cfg = cfg_3090(&owner, "run-1");
    let mut strays = Vec::new();
    let mut checks = PriceCheck {
        catalog: None,
        strays: &mut strays,
        clock: &clock,
    };

    let (pod, placement) = create_in_first_cloud(
        &guard,
        &cfg,
        &HashMap::new(),
        "NVIDIA GeForce RTX 3090",
        &mut checks,
    )
    .unwrap();

    assert_eq!(
        (pod.id.as_str(), placement.cloud),
        ("pod-1", CloudType::Secure)
    );
    assert_eq!(mock.count("POST /v2/pods"), 2);
    assert_eq!(db.intent_outcome(1).unwrap(), IntentOutcome::Absent);
    assert!(
        clock.elapsed() >= Duration::from_secs(180),
        "two lists, a minute apart"
    );
}

/// While the list cannot be read nothing is sent, and `--give-up-after-min` ends the wait as `Cancelled` with
/// the intent still open. Mutation: let the wait's `Cancelled` count as a capacity miss and the SECURE cloud
/// is tried: the guard reads the balance for a second create before it finds the class blocked.
#[test]
fn a_wait_for_an_unresolved_create_ends_at_give_up_and_leaves_it_open() {
    let mock = rents_but_answers(&[(500, "boom")]);
    mock.state.lock().unwrap().list_fails = true;
    let db = Db::open(":memory:").unwrap();
    let clock = WallClock::start();
    let guard = clock.guard(&mock, &db);
    let owner = db.pod_owner_prefix().unwrap();
    let cfg = ProvisionCfg {
        give_up_after: Some(Duration::from_secs(600)),
        ..cfg_3090(&owner, "run-1")
    };

    let error = provision_pod(&guard, &cfg, &HashMap::new(), |_| {}, &clock).unwrap_err();

    assert!(error.downcast_ref::<Cancelled>().is_some(), "{error:#}");
    assert_may_be_billing(&format!("{error:#}"), &owner.intent_name(1));
    assert_eq!(db.open_intents().unwrap().len(), 1);
    assert_eq!(mock.count("POST /v2/pods"), 1);
    assert_eq!(
        mock.count("GET /v2/billing/balance"),
        1,
        "no second create was attempted"
    );
    assert!(
        clock.elapsed() < Duration::from_secs(660),
        "{:?}",
        clock.elapsed()
    );
}

/// What a command that ends over a create with no known outcome has to say: which pod, that it may bill, and
/// what deletes it.
fn assert_may_be_billing(text: &str, pod_name: &str) {
    for part in [
        pod_name,
        "may be billing",
        "`poot-orchestrator reap`",
        "2 minutes",
    ] {
        assert!(text.contains(part), "no {part:?} in: {text}");
    }
}

/// A signal that ends an `exec` or a sweep while a create has no known outcome says that its pod may be
/// billing, under its name, instead of saying there is none. Mutation: drop the warning from either path.
#[test]
fn a_signal_with_an_unresolved_create_says_its_pod_may_be_billing() {
    let logpath = unique_temp_dir("signal-warning").join("log");
    set_log_sink(&logpath);
    let db = Db::open(":memory:").unwrap();
    let owner = db.pod_owner_prefix().unwrap();
    db.create_run(&exec_run("exec-1")).unwrap();
    db.create_run(&sweep_run("run-1", "provisioning", None))
        .unwrap();
    let of_exec = ledger_intent(&db, "exec-1", now_secs());
    let of_sweep = ledger_intent(&db, "run-1", now_secs());
    let new_lines = |seen: &mut usize| {
        let log = std::fs::read_to_string(&logpath).unwrap();
        let new = log[*seen..].to_string();
        *seen = log.len();
        new
    };
    let mut seen = 0;

    exec_signal_teardown(&db, &FakePods::default(), "exec-1", false).unwrap();
    let said = new_lines(&mut seen);
    assert_may_be_billing(&said, &owner.intent_name(of_exec));
    assert!(!said.contains("no pod to tear down"), "{said}");
    assert!(!said.contains(&owner.intent_name(of_sweep)), "{said}");

    finalize_on_signal(&db, &FakePods::default(), "run-1", false).unwrap();
    assert_may_be_billing(&new_lines(&mut seen), &owner.intent_name(of_sweep));
}

/// The warning never stands between a signal and the teardown: when the create intents cannot be read, the
/// run's pod is still deleted, and nothing claims there is no unresolved create. Mutation: return the read's
/// error before the teardown and both pods stay.
#[test]
fn a_signal_tears_the_pod_down_even_when_the_intents_cannot_be_read() {
    let db = Db::open(":memory:").unwrap();
    db.pod_owner_prefix().unwrap();
    let cloud = FakePods::default();
    for (run, pod) in [("exec-1", "pod-exec"), ("run-1", "pod-sweep")] {
        let record = if run == "exec-1" {
            exec_run(run)
        } else {
            sweep_run(run, "provisioning", None)
        };
        db.create_run(&record).unwrap();
        db.set_pod(run, pod, None, None).unwrap();
        cloud.seed(pod, "n", true);
    }
    db.break_intent_reads();

    exec_signal_teardown(&db, &cloud, "exec-1", false).unwrap();
    finalize_on_signal(&db, &cloud, "run-1", false).unwrap();

    assert_eq!(*cloud.deleted.borrow(), ["pod-exec", "pod-sweep"]);
}

/// POOT-1684 (item 2): a hard-killed sweep (`dead_owner`) whose create had no answer never armed a pod-side TTL
/// and never started work on the pod. Resolving the intent records the pod in the ledger as `reaping` without
/// attaching it to the dead run, so `resolve_open_intents` (`SpendGuard::tick`) and plain `reap` delete the
/// un-TTL'd pod at once instead of leaving it billing for 24 h, while the matching `run` still resumes `run-1`
/// to provision cleanly. By contrast, an active run whose owner is not provably dead keeps its adopted pod
/// attached and protected from `reap`.
#[test]
fn a_crash_with_an_unresolved_create_resumes_onto_its_pod() {
    // 1. Active run (owner not provably dead): adoption attaches the pod and plain `reap` spares it.
    let mock_live = crate::runpod::mock::Mock::start();
    mock_live.state.lock().unwrap().rented = Some(Vec::new());
    let db_live = Db::open(":memory:").unwrap();
    let args = run_args(&[]);
    stored_sweep(&db_live, "run-live", &args, &[], &live_owner(), None);
    let clock_live = WallClock::start();
    let intent_live = ledger_intent(&db_live, "run-live", clock_live.started - 5);
    let name_live = db_live.pod_owner_prefix().unwrap().intent_name(intent_live);
    mock_live.state.lock().unwrap().rented = Some(vec![("pod-live".into(), name_live)]);
    let guard_live = clock_live.guard(&mock_live, &db_live);

    resolve_open_intents(&db_live, &guard_live, &clock_live, None).unwrap();
    reap(&db_live, &guard_live, false).unwrap();
    assert_eq!(
        db_live.pod_id_for_run("run-live").unwrap().as_deref(),
        Some("pod-live")
    );
    assert_eq!(mock_live.rented().len(), 1, "active run's pod is kept");

    // 2. Hard-killed sweep (`dead_owner`): adoption marks the un-TTL'd pod `reaping` and deletes it instead of
    // attaching it to the dead sweep, while `resolve_run` resumes `run-1` via `Reprovision`.
    let mock = crate::runpod::mock::Mock::start();
    mock.state.lock().unwrap().rented = Some(Vec::new());
    let db = Db::open(":memory:").unwrap();
    stored_sweep(&db, "run-1", &args, &[], &dead_owner(), None);
    let clock = WallClock::start();
    let intent = ledger_intent(&db, "run-1", clock.started - 5);
    let name = db.pod_owner_prefix().unwrap().intent_name(intent);
    mock.state.lock().unwrap().rented = Some(vec![("pod-1".into(), name)]);
    let guard = clock.guard(&mock, &db);

    resolve_open_intents(&db, &guard, &clock, None).unwrap();
    assert!(
        mock.rented().is_empty(),
        "hard-killed sweep's un-TTL'd pod must be deleted on adoption"
    );
    assert_eq!(db.pod_id_for_run("run-1").unwrap(), None);
    assert_eq!(pod_status(&db, "pod-1"), "terminated");

    let (resumed, endpoint) = resolve_run(&db, &guard, &args, &[], "abc", Duration::ZERO).unwrap();
    assert_eq!(resumed.id, "run-1");
    assert_eq!(resumed.pod_id, None);
    assert_eq!(endpoint, None);
}

/// A clock whose first sleep makes a late pod appear in the cloud.
struct AppearsLate<'a> {
    cloud: &'a FakePods,
    name: String,
}

impl Clock for AppearsLate<'_> {
    fn now(&self) -> crate::clock::Timestamp {
        crate::clock::Timestamp::from_secs(0)
    }
    fn monotonic(&self) -> crate::clock::Tick {
        crate::clock::Tick::ZERO
    }
    fn sleep_until(&self, _target: crate::clock::Tick) {
        assert!(
            self.cloud.deleted.borrow().is_empty(),
            "looked on after the delete"
        );
        self.cloud.seed("late-pod", &self.name, true);
    }
}

/// `halt --now` does not stop while a create has no known outcome: the pod that shows up in a later list is
/// deleted too, and it goes through the ledger. Mutation: reap once and return and the late pod stays.
#[test]
fn halt_now_waits_for_the_pod_of_an_unresolved_create_and_deletes_it() {
    let db = Db::open(":memory:").unwrap();
    let intent = ledger_intent(&db, "run-1", now_secs());
    let cloud = FakePods::default();
    let clock = AppearsLate {
        cloud: &cloud,
        name: db.pod_owner_prefix().unwrap().intent_name(intent),
    };

    assert_eq!(halt_now(&db, &cloud, &clock).unwrap(), 1);

    assert_eq!(*cloud.deleted.borrow(), ["late-pod"]);
    assert!(db.open_intents().unwrap().is_empty());
    let billed = db.spend_holds(None, None).unwrap();
    assert_eq!(billed.len(), 1);
    assert!(billed[0].deleted_at.is_some());
}

/// A clock that makes a pod appear in the cloud during the first wait, and gives up on a loop that never ends.
struct AppearsOnce<'a> {
    cloud: &'a FakePods,
    name: String,
    sleeps: Cell<u32>,
}

impl Clock for AppearsOnce<'_> {
    fn now(&self) -> crate::clock::Timestamp {
        crate::clock::Timestamp::from_secs(0)
    }
    fn monotonic(&self) -> crate::clock::Tick {
        crate::clock::Tick::ZERO
    }
    fn sleep_until(&self, _target: crate::clock::Tick) {
        assert!(self.sleeps.get() < 50, "runaway halt loop");
        if self.sleeps.get() == 0 {
            self.cloud.seed("late-pod", &self.name, true);
        }
        self.sleeps.set(self.sleeps.get() + 1);
    }
}

/// A refused delete in the first pass does not end `halt --now`: it goes on to retry that pod and to wait for
/// the pod of a create with no known outcome. Mutation: return the first pass's delete error and the late pod
/// is never looked for.
#[test]
fn halt_now_goes_on_after_a_refused_delete_while_a_create_is_unresolved() {
    let db = Db::open(":memory:").unwrap();
    let intent = ledger_intent(&db, "run-1", now_secs());
    let owner = db.pod_owner_prefix().unwrap();
    let cloud = FakePods::default();
    cloud.seed("orphan", &owner.intent_name(99), true);
    cloud.refuse_next_deletes.set(1);
    let clock = AppearsOnce {
        cloud: &cloud,
        name: owner.intent_name(intent),
        sleeps: Cell::new(0),
    };

    assert_eq!(halt_now(&db, &cloud, &clock).unwrap(), 2);

    assert_eq!(*cloud.deleted.borrow(), ["orphan", "late-pod"]);
    assert!(db.open_intents().unwrap().is_empty());
}

/// With nothing unresolved and nothing in the ledger, a listed pod whose delete was refused still keeps
/// `halt --now` going: it never reports success over a pod it could not delete. Mutation: judge it done by the
/// ledger and the intents alone.
#[test]
fn halt_now_does_not_succeed_over_a_pod_it_could_not_delete() {
    let db = Db::open(":memory:").unwrap();
    let owner = db.pod_owner_prefix().unwrap();
    let cloud = FakePods::default();
    cloud.seed("orphan", &owner.intent_name(99), true);
    cloud.refuse_next_deletes.set(3);

    assert_eq!(halt_now(&db, &cloud, &FakeClock::default()).unwrap(), 1);

    assert!(cloud.ids().is_empty());
}

/// A ledger pod `pod_id` known for 100 seconds: past the listing grace, so a list without it makes
/// `reconcile_listed` record it gone.
fn pod_known_past_the_grace(db: &Db, pod_id: &str) {
    let intent = ledger_intent(db, "run-1", now_secs() - 300);
    db.intent_created(intent, pod_id, 0.22, now_secs() - 100)
        .unwrap();
}

/// `halt --now` sends a DELETE for every pod the ledger has live, even when a list no longer shows a pod known
/// past the grace: a list that omits a live pod must not stand in for its delete. Mutation: delete by id only
/// what the ledger still has live after the list was reconciled, and no DELETE is sent.
#[test]
fn halt_now_sends_a_delete_for_a_ledger_pod_the_list_omits_past_the_grace() {
    let db = Db::open(":memory:").unwrap();
    pod_known_past_the_grace(&db, "omitted-pod");
    let cloud = FakePods::default();

    assert_eq!(halt_now(&db, &cloud, &FakeClock::default()).unwrap(), 1);

    assert_eq!(*cloud.deleted.borrow(), ["omitted-pod"]);
}

/// While that DELETE is refused, `halt --now` does not return: neither the list that omits the pod nor the
/// ledger that then records it gone is a confirmation. Mutations: only move the by-id deletes ahead of the
/// list, taking the ids from the ledger each time, and the reconcile drops the pod and the command succeeds
/// with no delete accepted.
#[test]
fn halt_now_does_not_succeed_until_the_delete_of_an_omitted_ledger_pod_does() {
    let db = Db::open(":memory:").unwrap();
    pod_known_past_the_grace(&db, "omitted-pod");
    let cloud = FakePods::default();
    cloud.refuse_next_deletes.set(4);
    let clock = FakeClock::default();

    assert_eq!(halt_now(&db, &cloud, &clock).unwrap(), 1);

    assert_eq!(*cloud.deleted.borrow(), ["omitted-pod"]);
    assert_eq!(cloud.refuse_next_deletes.get(), 0, "every refusal was met");
    assert_eq!(
        clock.sleeps.borrow().len(),
        4,
        "one try before each list, and a wait after each refusal"
    );
}

/// A cloud in which a second pod, already past the listing grace, enters the ledger while the first DELETE is
/// in flight.
struct RecordsDuringDelete<'a> {
    db: &'a Db,
    cloud: &'a FakePods,
    recorded: Cell<bool>,
}

impl PodApi for RecordsDuringDelete<'_> {
    fn get_pod(&self, id: &str) -> Result<Pod> {
        self.cloud.get_pod(id)
    }
    fn list_pods(&self) -> Result<Vec<Pod>> {
        self.cloud.list_pods()
    }
    fn gpu_catalog(&self) -> Result<GpuCatalog> {
        self.cloud.gpu_catalog()
    }
    fn delete_pod(&self, id: &str) -> Result<()> {
        if !self.recorded.replace(true) {
            pod_known_past_the_grace(self.db, "recorded-meanwhile");
        }
        self.cloud.delete_pod(id)
    }
}

/// A pod that enters the ledger while the deletes by id are running gets its DELETE too, although the next list
/// omits it and the ledger then records it gone. Mutation: reconcile the list before remembering what the
/// ledger has live, and the command succeeds with one pod never sent a DELETE.
#[test]
fn halt_now_deletes_a_pod_recorded_while_its_first_deletes_run() {
    let db = Db::open(":memory:").unwrap();
    pod_known_past_the_grace(&db, "omitted-pod");
    let cloud = FakePods::default();
    let racing = RecordsDuringDelete {
        db: &db,
        cloud: &cloud,
        recorded: Cell::new(false),
    };

    assert_eq!(halt_now(&db, &racing, &FakeClock::default()).unwrap(), 2);

    assert_eq!(
        *cloud.deleted.borrow(),
        ["omitted-pod", "recorded-meanwhile"]
    );
}

/// The pods the ledger knows are deleted before the first list is read, so a list that fails does not keep
/// them alive; the command still fails with the list's error, naming any pod whose delete was not accepted.
#[test]
fn halt_now_deletes_the_known_pods_before_a_first_list_that_fails() {
    let db = Db::open(":memory:").unwrap();
    pod_known_past_the_grace(&db, "known-pod");
    let cloud = FakePods::default();
    cloud.refuse_list.set(true);

    let error = halt_now(&db, &cloud, &FakeClock::default()).unwrap_err();

    assert_eq!(*cloud.deleted.borrow(), ["known-pod"]);
    assert!(format!("{error:#}").contains("503"), "{error:#}");
    assert!(!format!("{error:#}").contains("known-pod"), "{error:#}");

    pod_known_past_the_grace(&db, "stuck-pod");
    cloud.refuse_delete.set(true);
    let error = halt_now(&db, &cloud, &FakeClock::default()).unwrap_err();
    let text = format!("{error:#}");
    assert!(
        text.contains("stuck-pod") && text.contains("not confirmed deleted"),
        "{text}"
    );
}

/// A clock that notes what had been deleted by its first wait, then lets the runs be read again.
struct HealsRunReads<'a> {
    db: &'a Db,
    cloud: &'a FakePods,
    deleted_by_the_first_wait: RefCell<Option<Vec<String>>>,
}

impl Clock for HealsRunReads<'_> {
    fn now(&self) -> crate::clock::Timestamp {
        crate::clock::Timestamp::from_secs(0)
    }
    fn monotonic(&self) -> crate::clock::Tick {
        crate::clock::Tick::ZERO
    }
    fn sleep_until(&self, _target: crate::clock::Tick) {
        let mut first = self.deleted_by_the_first_wait.borrow_mut();
        assert!(first.is_none(), "it healed after one wait");
        *first = Some(self.cloud.deleted.borrow().clone());
        self.db.break_run_reads(false);
    }
}

/// Bookkeeping that fails does not hold back the deletes by id: they need only the ledger. Mutation: run the
/// stale-claim and list passes, which read the runs, ahead of the deletes and give up on their error.
#[test]
fn halt_now_deletes_by_id_while_other_bookkeeping_fails() {
    let db = Db::open(":memory:").unwrap();
    pod_known_past_the_grace(&db, "known-pod");
    let cloud = FakePods::default();
    db.break_run_reads(true);
    let clock = HealsRunReads {
        db: &db,
        cloud: &cloud,
        deleted_by_the_first_wait: RefCell::new(None),
    };

    assert_eq!(halt_now(&db, &cloud, &clock).unwrap(), 1);

    assert_eq!(
        clock.deleted_by_the_first_wait.into_inner(),
        Some(vec!["known-pod".to_string()])
    );
}

/// `halt --now` deletes only what is this database's: the pods of its ledger, by id, and listed pods under its
/// owner prefix. A pod of another database, an unrelated pod and a pod record the ledger does not have are
/// left alone. Mutation: seed the deletes by id from the pod records and the recorded stranger is deleted.
#[test]
fn halt_now_deletes_only_its_ledgers_pods_and_its_prefix() {
    let db = Db::open(":memory:").unwrap();
    pod_known_past_the_grace(&db, "ledger-pod");
    db.create_pod_record("recorded-stranger", "L40S", "SECURE", None, "img")
        .unwrap();
    let other = Db::open(":memory:").unwrap().pod_owner_prefix().unwrap();
    let cloud = FakePods::default();
    cloud.seed("other-databases-pod", &other.intent_name(1), true);
    cloud.seed("unrelated-pod", "someones-other-pod", true);
    cloud.seed("recorded-stranger", "someones-recorded-pod", true);
    cloud.seed(
        "prefixed-orphan",
        &db.pod_owner_prefix().unwrap().intent_name(99),
        true,
    );

    assert_eq!(halt_now(&db, &cloud, &FakeClock::default()).unwrap(), 2);

    assert_eq!(*cloud.deleted.borrow(), ["ledger-pod", "prefixed-orphan"]);
    assert_eq!(
        cloud.ids(),
        ["other-databases-pod", "unrelated-pod", "recorded-stranger"]
    );
}

/// A first list that fails ends `halt --now` at once with its error (a missing or revoked key shows at once).
#[test]
fn halt_now_returns_the_error_of_a_first_list_that_fails() {
    let db = Db::open(":memory:").unwrap();
    let cloud = FakePods::default();
    cloud.refuse_list.set(true);
    let clock = FakeClock::default();

    let error = halt_now(&db, &cloud, &clock).unwrap_err();

    assert!(format!("{error:#}").contains("503"), "{error:#}");
    assert!(clock.sleeps.borrow().is_empty());
}

/// `halt --now` deletes a pod the ledger knows even when the list does not show it yet. Mutation: delete only
/// what is listed and the young ledger pod stays.
#[test]
fn halt_now_deletes_a_ledger_pod_the_list_does_not_show_yet() {
    let db = Db::open(":memory:").unwrap();
    let intent = ledger_intent(&db, "run-1", now_secs());
    db.intent_created(intent, "unlisted-pod", 0.22, now_secs())
        .unwrap();
    let cloud = FakePods::default();

    assert_eq!(halt_now(&db, &cloud, &FakeClock::default()).unwrap(), 1);

    assert_eq!(*cloud.deleted.borrow(), ["unlisted-pod"]);
    assert!(db.spend_live_pods().unwrap().is_empty());
}

/// A pod list or tick that fails while an unresolved create is waited for ends provisioning: nothing says
/// whether a pod was rented, so no other cloud is tried. Mutation: pass the wait's error through as it is and
/// the loop counts it as a capacity miss.
#[test]
fn a_wait_that_fails_ends_provisioning() {
    struct Broken(Cell<u32>);
    impl PodApi for Broken {
        fn get_pod(&self, _id: &str) -> Result<Pod> {
            unimplemented!("no pod is made")
        }
        fn list_pods(&self) -> Result<Vec<Pod>> {
            unimplemented!("no pod is made")
        }
        fn gpu_catalog(&self) -> Result<GpuCatalog> {
            unimplemented!("no price cap")
        }
        fn delete_pod(&self, _id: &str) -> Result<()> {
            unimplemented!("no pod is made")
        }
    }
    impl PodCreate for Broken {
        fn create_pod(&self, _spec: &CreateSpec<'_>) -> Result<Pod> {
            self.0.set(self.0.get() + 1);
            Err(CreateHold::Ambiguous {
                intent: 1,
                cause: "timeout".into(),
            }
            .into())
        }
        fn tick(&self) -> Result<()> {
            if self.0.get() > 0 {
                bail!("database is locked");
            }
            Ok(())
        }
        fn intent_outcome(&self, _intent: i64) -> Result<IntentOutcome> {
            unimplemented!("the tick fails first")
        }
        fn claim_admission(&self) -> ClaimAdmission<'_> {
            unimplemented!("no pod is taken over")
        }
    }
    let logpath = unique_temp_dir("wait-fail-warning").join("log");
    set_log_sink(&logpath);
    let owner = Db::open(":memory:").unwrap().pod_owner_prefix().unwrap();
    let pods = Broken(Cell::new(0));

    let error = provision_pod(
        &pods,
        &cfg_3090(&owner, "run-1"),
        &HashMap::new(),
        |_| {},
        &FakeClock::default(),
    )
    .unwrap_err();

    assert!(error.downcast_ref::<Unrecoverable>().is_some(), "{error:#}");
    assert_may_be_billing(&format!("{error:#}"), &owner.intent_name(1));
    let logged = std::fs::read_to_string(&logpath).unwrap();
    assert_may_be_billing(&logged, &owner.intent_name(1));
    assert_eq!(
        pods.0.get(),
        1,
        "one create, no other cloud and no other pass"
    );
}

/// POOT-1684 (item 6 / R4): when `resolve_open_intents` ends over open intents (either because `tick` fails
/// with a non-give-up error or because `give_up_after` expires on the first intent), it emits the
/// `may be billing` warning for every remaining open intent, not only the first or none.
/// Mutation: omit the warning in `await_intent`'s `cannot_follow` or omit the remaining-intents loop in
/// `resolve_open_intents`.
#[test]
fn resolve_open_intents_warns_for_every_open_intent_when_a_wait_fails() {
    struct FailingTick;
    impl PodApi for FailingTick {
        fn get_pod(&self, _id: &str) -> Result<Pod> {
            unimplemented!()
        }
        fn list_pods(&self) -> Result<Vec<Pod>> {
            unimplemented!()
        }
        fn gpu_catalog(&self) -> Result<GpuCatalog> {
            unimplemented!()
        }
        fn delete_pod(&self, _id: &str) -> Result<()> {
            unimplemented!()
        }
    }
    impl PodCreate for FailingTick {
        fn create_pod(&self, _spec: &CreateSpec<'_>) -> Result<Pod> {
            unimplemented!()
        }
        fn tick(&self) -> Result<()> {
            bail!("database is locked")
        }
        fn intent_outcome(&self, _intent: i64) -> Result<IntentOutcome> {
            Ok(IntentOutcome::Open)
        }
        fn claim_admission(&self) -> ClaimAdmission<'_> {
            unimplemented!()
        }
    }

    let logpath = unique_temp_dir("resolve-open-warning").join("log");
    set_log_sink(&logpath);
    let db = Db::open(":memory:").unwrap();
    let owner = db.pod_owner_prefix().unwrap();
    let i1 = ledger_intent(&db, "run-1", now_secs());
    let i2 = ledger_intent(&db, "run-2", now_secs());

    let err = resolve_open_intents(&db, &FailingTick, &FakeClock::default(), None).unwrap_err();
    assert!(err.downcast_ref::<Unrecoverable>().is_some(), "{err:#}");
    assert_may_be_billing(&format!("{err:#}"), &owner.intent_name(i1));
    let logged = std::fs::read_to_string(&logpath).unwrap();
    assert_may_be_billing(&logged, &owner.intent_name(i1));
    assert_may_be_billing(&logged, &owner.intent_name(i2));
}

/// The spend ledger follows reconcile: a pod a successful list no longer shows stops accruing, and a young one
/// stays. Mutation: drop the ledger loop in `reconcile_listed` and the old pod stays live.
#[test]
fn reconcile_closes_ledger_pods_runpod_no_longer_lists() {
    let db = Db::open(":memory:").unwrap();
    let now = now_secs();
    for (pod, age) in [("old", 3600), ("young", 5)] {
        let intent = ledger_intent(&db, "run-1", now - age);
        db.intent_created(intent, pod, 0.22, now - age).unwrap();
    }
    reconcile_listed(&db, &[], now).unwrap();
    let live: Vec<String> = db
        .spend_live_pods()
        .unwrap()
        .into_iter()
        .map(|p| p.pod_id)
        .collect();
    assert_eq!(live, ["young"]);
}

/// An adopted pod is first known long after its create, so the listing grace counts from when it was
/// recorded: a list requested before another observer adopted it, or soon after, does not make it gone, in
/// the ledger or in its record. Once it has been known for the grace, a list without it does. Mutations:
/// anchor the grace on the create (`created_at`) in either loop of `reconcile_listed`.
#[test]
fn a_pod_adopted_moments_ago_survives_a_list_that_does_not_show_it() {
    let db = Db::open(":memory:").unwrap();
    db.create_run(&exec_run("exec-1")).unwrap();
    let adopted_at = now_secs();
    let intent = ledger_intent(&db, "exec-1", adopted_at - 200);
    db.intent_created(intent, "pod-1", 0.22, adopted_at)
        .unwrap();
    let live = |db: &Db| -> Vec<String> {
        let rows = db.spend_live_pods().unwrap();
        rows.into_iter().map(|p| p.pod_id).collect()
    };

    for after in [-1, 0, LISTING_GRACE_SECS - 1] {
        reconcile_listed(&db, &[], adopted_at + after).unwrap();
        assert_eq!(live(&db), ["pod-1"], "the ledger, list at {after} s");
        assert_eq!(
            pod_status(&db, "pod-1"),
            "provisioning",
            "the record, list at {after} s"
        );
    }

    reconcile_listed(&db, &[], adopted_at + LISTING_GRACE_SECS).unwrap();
    assert!(live(&db).is_empty());
    assert_eq!(pod_status(&db, "pod-1"), "terminated");
}

/// An open create intent of `plan`, sent at `sent_at`.
fn ledger_intent(db: &Db, plan: &str, sent_at: i64) -> i64 {
    db.insert_intent(
        &NewIntent {
            plan_id: plan,
            class: "NVIDIA GeForce RTX 3090",
            gpu: "NVIDIA GeForce RTX 3090",
            cloud: "SECURE",
            rate: 0.22,
            expires_at: sent_at + 3 * 3600,
        },
        sent_at,
    )
    .unwrap()
}

/// POOT-1638 (e): the pod's `updated_at` is unchanged by being recorded gone (the dashboard ends its billing
/// span there). Mutation: record it through `set_pod_status`, which stamps `updated_at`.
#[test]
fn reconcile_keeps_updated_at() {
    let db = Db::open(":memory:").unwrap();
    aged_pod(&db, "p1", "busy");
    reconcile(&db, &FakePods::default()).unwrap();
    let pod = db.pod_record("p1").unwrap().unwrap();
    assert_eq!(pod.status, "terminated");
    assert_eq!(pod.updated_at, OLD_UPDATED);
}

/// `reap` reconciles from the list it already read (one list, not two) before its orphan pass.
#[test]
fn reap_records_gone_pods_from_its_own_list() {
    let db = Db::open(":memory:").unwrap();
    aged_pod(&db, "p1", "busy");
    reap(&db, &FakePods::default(), false).unwrap();
    assert_eq!(pod_status(&db, "p1"), "terminated");
}

/// SC-001: a pod exists in the cloud with no DB record (here the fake creates it and records nothing), and
/// `reap_targets` still selects it, by the state database's prefix. Selecting by the old `poot-bench-` prefix
/// (or any prefix the created name does not carry) leaves it running.
#[test]
fn reap_selects_a_pod_whose_creation_crashed_before_it_was_recorded() {
    let db = Db::open(":memory:").unwrap();
    let owner = db.pod_owner_prefix().unwrap();
    let cloud = FakePods::default();

    cloud
        .create_pod(&CreateSpec {
            owner: &owner,
            run_id: "run-1",
            class: "NVIDIA L40S",
            image: "img",
            gpu_type_id: "NVIDIA L40S",
            cloud_type: CloudType::Secure,
            gpu_count: 1,
            container_disk_gb: 10,
            ports: &["22/tcp"],
            env: &HashMap::new(),
            network_volume_id: None,
            data_center_ids: &[],
        })
        .unwrap();

    let pods = cloud.list_pods().unwrap();
    assert_eq!(pods.len(), 1, "the create call went through");
    assert_eq!(
        pods[0].name,
        owner.intent_name(1),
        "named <owner prefix>i<intent id>"
    );
    assert!(
        db.live_pod_ids().unwrap().is_empty(),
        "the pod was never recorded"
    );

    let targets = reap_targets(&pods, &owner, &db.reap_protection().unwrap(), false);
    assert_eq!(targets, vec![pods[0].id.clone()]);

    assert_eq!(reap(&db, &cloud, false).unwrap(), 1);
    assert!(cloud.ids().is_empty(), "reap deleted the unrecorded pod");
}

/// SC-004: a pod that carries another state database's prefix is not selected, by `reap_targets` or
/// by `reap` (forced or not). Matching every `poot-orch-` prefix selects the second database's pod.
#[test]
fn reap_never_selects_another_state_databases_pod() {
    let db_a = Db::open(":memory:").unwrap();
    let db_b = Db::open(":memory:").unwrap();
    let (owner_a, owner_b) = (
        db_a.pod_owner_prefix().unwrap(),
        db_b.pod_owner_prefix().unwrap(),
    );
    assert_ne!(
        owner_a, owner_b,
        "the two databases have their own prefixes"
    );
    let cloud = FakePods::default();
    cloud.seed("pod-a", &owner_a.intent_name(1), true);
    cloud.seed("pod-b", &owner_b.intent_name(1), true);

    let pods = cloud.list_pods().unwrap();
    for force in [false, true] {
        assert_eq!(
            reap_targets(&pods, &owner_a, &ReapProtection::default(), force),
            vec!["pod-a".to_string()],
            "force={force}: only database A's pod"
        );
    }

    assert_eq!(reap(&db_a, &cloud, true).unwrap(), 1);
    assert_eq!(
        cloud.ids(),
        vec!["pod-b".to_string()],
        "database B's pod survives A's forced reap"
    );
}

/// Reap is honest about a pod the API will not delete: every target is tried, the error names the
/// pod, and the count of deleted pods does not include it.
#[test]
fn reap_reports_a_pod_the_api_would_not_delete() {
    let db = Db::open(":memory:").unwrap();
    let owner = db.pod_owner_prefix().unwrap();
    let cloud = FakePods::refusing_deletes();
    cloud.seed("stuck-pod", &owner.intent_name(1), true);

    let err = reap(&db, &cloud, false).unwrap_err();
    assert!(
        format!("{err:#}").contains("stuck-pod"),
        "the error names the pod: {err:#}"
    );
    assert_eq!(cloud.ids(), vec!["stuck-pod".to_string()]);
}

/// SC-002, site 1 (`exec`): a refused delete returns the error and leaves the run non-terminal, so
/// the pod stays recorded live and protected. The control shows the same call finishing the run once
/// the API confirms. `let _ = delete_pod(..)` marks the run done and the pod unprotected.
#[test]
fn exec_teardown_failure_keeps_the_pod_recorded_live() {
    let db = Db::open(":memory:").unwrap();
    db.create_run(&exec_run("exec-1")).unwrap();
    db.set_pod("exec-1", "pod-1", None, None).unwrap();

    let stuck = FakePods::refusing_deletes();
    stuck.seed("pod-1", "poot-orch-x-exec-1-a1", true);
    let err = finish_exec_pod(&db, &stuck, "exec-1", "pod-1", "done").unwrap_err();
    assert!(format!("{err:#}").contains("pod-1"), "{err:#}");
    assert_eq!(db.run_status("exec-1").unwrap().as_deref(), Some("running"));
    assert_eq!(db.reap_protection().unwrap().pod_ids, vec!["pod-1"]);

    let cloud = FakePods::default();
    cloud.seed("pod-1", "poot-orch-x-exec-1-a1", true);
    finish_exec_pod(&db, &cloud, "exec-1", "pod-1", "done").unwrap();
    assert_eq!(db.run_status("exec-1").unwrap().as_deref(), Some("done"));
    assert!(cloud.ids().is_empty());
}

/// SC-002, site 2 (`run` teardown): a refused delete returns the error, the pod record stays `busy`
/// and the run keeps its phase. The control confirms the same call terminates the pod and finishes
/// the run. `let _ = delete_pod(..)` records the pod terminated and the run done.
#[test]
fn run_teardown_failure_keeps_the_pod_recorded_live() {
    let db = Db::open(":memory:").unwrap();
    db.create_run(&sweep_run("run-1", "gathering", None))
        .unwrap();
    db.create_pod_record("pod-1", "L40S", "SECURE", None, "img")
        .unwrap();
    db.set_pod("run-1", "pod-1", None, None).unwrap();
    db.assign_pod("pod-1", "run-1").unwrap();
    let pod_status = |db: &Db| db.live_pods().unwrap().first().map(|p| p.status.clone());

    let stuck = FakePods::refusing_deletes();
    stuck.seed("pod-1", "poot-orch-x-run-1-a1", true);
    let err = finish_run(&db, &stuck, "run-1", Some("pod-1"), false, "done").unwrap_err();
    assert!(format!("{err:#}").contains("pod-1"), "{err:#}");
    assert_eq!(pod_status(&db).as_deref(), Some("busy"));
    assert_eq!(
        db.run_status("run-1").unwrap().as_deref(),
        Some("gathering")
    );

    let cloud = FakePods::default();
    cloud.seed("pod-1", "poot-orch-x-run-1-a1", true);
    finish_run(&db, &cloud, "run-1", Some("pod-1"), false, "done").unwrap();
    assert_eq!(pod_status(&db), None, "terminated pods are not live");
    assert_eq!(db.run_status("run-1").unwrap().as_deref(), Some("done"));
    assert!(cloud.ids().is_empty());
}

fn run_args(extra: &[&str]) -> RunArgs {
    let mut argv = vec![
        "poot-orchestrator",
        "run",
        "--budget-usd",
        "5",
        "--max-burn-usd-per-hour",
        "5",
    ];
    argv.extend_from_slice(extra);
    let Command::Run(args) = Cli::try_parse_from(argv).unwrap().command else {
        panic!("`run` parses to Command::Run");
    };
    args
}

fn named_models(ids: &[&str]) -> Vec<Model> {
    let toml: String = ids
        .iter()
        .map(|id| {
            format!("[[model]]\nid = \"{id}\"\nframeworks.poot = {{ precision = \"bf16\" }}\n")
        })
        .collect();
    parse_manifest_models(&toml).unwrap()
}

/// An unfinished sweep of exactly what `args` and `models` ask for, owned by `owner`, holding `pod`.
fn stored_sweep(
    db: &Db,
    id: &str,
    args: &RunArgs,
    models: &[Model],
    owner: &ExecOwner,
    pod: Option<&str>,
) {
    let run = requested_run(args, models, "abc", id.into());
    db.create_run_with_owner(
        &Run {
            status: "sweeping".into(),
            ..run
        },
        Some(owner),
    )
    .unwrap();
    if let Some(pod) = pod {
        db.create_pod_record(pod, "L40S", "SECURE", None, "img")
            .unwrap();
        db.set_pod(id, pod, None, None).unwrap();
        db.assign_pod(pod, id).unwrap();
    }
}

fn live_owner() -> ExecOwner {
    ExecOwner::current().unwrap()
}

/// An owner process that no longer exists: this process's identity with another start time.
fn dead_owner() -> ExecOwner {
    ExecOwner {
        start_ticks: "1".into(),
        ..ExecOwner::current().unwrap()
    }
}

/// SC-002, site 3 (`resolve_run` on a stale run): RunPod says the recorded pod does not exist, so the dead
/// owner's run is aborted; a refused delete returns the error and neither the run nor the pod record
/// changes. `let _ = delete_pod(..)` aborts the run and forgets the pod.
#[test]
fn stale_run_abort_failure_keeps_the_pod_recorded_live() {
    let db = Db::open(":memory:").unwrap();
    let args = run_args(&[]);
    stored_sweep(&db, "run-1", &args, &[], &dead_owner(), Some("pod-1"));

    let stuck = FakePods::refusing_deletes();
    let err = resolve_run(&db, &stuck, &args, &[], "abc", Duration::ZERO).unwrap_err();
    assert!(format!("{err:#}").contains("pod-1"), "{err:#}");
    assert_eq!(db.run_status("run-1").unwrap().as_deref(), Some("sweeping"));
    assert_eq!(db.run_owner("run-1").unwrap(), Some(dead_owner()));
    assert_eq!(
        db.live_pods().unwrap().first().map(|p| p.status.as_str()),
        Some("busy")
    );

    let cloud = FakePods::default();
    let (fresh, endpoint) = resolve_run(&db, &cloud, &args, &[], "abc", Duration::ZERO).unwrap();
    assert_ne!(fresh.id, "run-1", "a new run replaces the aborted one");
    assert_eq!(endpoint, None);
    assert_eq!(db.run_status("run-1").unwrap().as_deref(), Some("aborted"));
    assert!(
        db.live_pods().unwrap().is_empty(),
        "the pod record is terminated"
    );
}

/// A pod RunPod reports RUNNING without an SSH endpoint yet is booting, not gone: the same request resumes its
/// dead owner's run once the pod publishes the endpoint, instead of buying a second pod beside it. Mutations:
/// judge a no-endpoint pod gone (`None if within_provision_window => Gone`) and the pod is deleted; decide
/// `Leave` for a booting pod and the request gets a new run.
#[test]
fn a_booting_pod_is_waited_for_and_resumed() {
    let db = Db::open(":memory:").unwrap();
    let args = run_args(&[]);
    stored_sweep(&db, "run-1", &args, &[], &dead_owner(), Some("pod-1"));
    let cloud = FakePods::default();
    cloud.seed("pod-1", "poot-orch-x-i1", false);
    cloud.publishes_ssh_at_read.set(Some(3));

    let (resumed, endpoint) = resolve_run(&db, &cloud, &args, &[], "abc", Duration::ZERO).unwrap();

    assert_eq!(resumed.id, "run-1");
    assert_eq!(endpoint, Some(("1.2.3.4".into(), 40022)));
    assert_eq!(cloud.ids(), ["pod-1"]);
    assert!(cloud.deleted.borrow().is_empty());
}

/// A booting pod that publishes nothing within the provision timeout is deleted and its run aborted, so the new
/// run buys a pod only once the old one is gone.
#[test]
fn a_booting_pod_that_never_publishes_is_deleted_before_a_new_run() {
    let db = Db::open(":memory:").unwrap();
    let args = run_args(&["--provision-timeout-s", "0"]);
    stored_sweep(&db, "run-1", &args, &[], &dead_owner(), Some("pod-1"));
    let cloud = FakePods::default();
    cloud.seed("pod-1", "poot-orch-x-i1", false);

    let (fresh, endpoint) = resolve_run(&db, &cloud, &args, &[], "abc", Duration::ZERO).unwrap();

    assert_ne!(fresh.id, "run-1");
    assert_eq!(endpoint, None);
    assert_eq!(*cloud.deleted.borrow(), ["pod-1"]);
    assert_eq!(db.run_status("run-1").unwrap().as_deref(), Some("aborted"));
}

/// Two `run`s with different models in one state database each get their own run, and neither touches the
/// other's pod, booting or not. Mutation: drop the request filter from `resumable_runs` (the old
/// "the one active run") and the second run attaches to, then aborts, the first's.
#[test]
fn concurrent_runs_of_different_models_never_touch_each_other() {
    let db = Db::open(":memory:").unwrap();
    let a_models = named_models(&["a"]);
    let args = run_args(&[]);
    stored_sweep(&db, "run-a", &args, &a_models, &dead_owner(), Some("pod-a"));
    let cloud = FakePods::default();
    cloud.seed("pod-a", "poot-orch-x-run-a-a1", true);

    let (b, endpoint) = resolve_run(
        &db,
        &cloud,
        &args,
        &named_models(&["b"]),
        "abc",
        Duration::ZERO,
    )
    .unwrap();

    assert_ne!(b.id, "run-a");
    assert_eq!(endpoint, None);
    assert_eq!(db.run_status("run-a").unwrap().as_deref(), Some("sweeping"));
    assert_eq!(cloud.ids(), ["pod-a"]);
    assert_eq!(
        db.pod_id_for_run("run-a").unwrap().as_deref(),
        Some("pod-a")
    );
}

/// A run whose owner process is alive is never resumed, even by the identical request, and reap never
/// selects its pod. Mutation: drop the owner filter from `resumable_runs` and the identical request attaches.
#[test]
fn a_run_with_a_live_owner_is_not_resumed_and_its_pod_is_not_reaped() {
    let db = Db::open(":memory:").unwrap();
    let args = run_args(&[]);
    stored_sweep(&db, "run-1", &args, &[], &live_owner(), Some("pod-1"));
    let cloud = FakePods::default();
    let name = db.pod_owner_prefix().unwrap().intent_name(1);
    cloud.seed("pod-1", &name, true);

    let (fresh, _) = resolve_run(&db, &cloud, &args, &[], "abc", Duration::ZERO).unwrap();

    assert_ne!(fresh.id, "run-1");
    let targets = reap_targets(
        &cloud.list_pods().unwrap(),
        &db.pod_owner_prefix().unwrap(),
        &db.reap_protection().unwrap(),
        false,
    );
    assert!(targets.is_empty(), "{targets:?}");
}

/// The same request whose owner is dead is resumed: onto its live pod if there is one, else it provisions.
#[test]
fn a_matching_request_resumes_a_run_whose_owner_is_dead() {
    let db = Db::open(":memory:").unwrap();
    let args = run_args(&[]);
    stored_sweep(&db, "run-1", &args, &[], &dead_owner(), Some("pod-1"));
    let cloud = FakePods::default();
    cloud.seed("pod-1", "poot-orch-x-run-1-a1", true);

    let (resumed, endpoint) = resolve_run(&db, &cloud, &args, &[], "abc", Duration::ZERO).unwrap();

    assert_eq!(resumed.id, "run-1");
    assert!(endpoint.is_some());
    let owner = live_owner();
    let req = requested_run(&args, &[], "abc", "x".into());
    assert!(
        db.resumable_runs(&req, |o| if *o == owner {
            OwnerLiveness::Live
        } else {
            OwnerLiveness::Dead
        })
        .unwrap()
        .is_empty(),
        "the resuming process now owns it"
    );
}

/// Another model set, repeat count, GPU list or ref is another request: never resumed.
#[test]
fn a_non_matching_request_never_resumes() {
    let args = run_args(&[]);

    for (case, other, models) in [
        ("models", run_args(&[]), named_models(&["b"])),
        (
            "repeats",
            run_args(&["--repeats", "5"]),
            named_models(&["a"]),
        ),
        (
            "gpus",
            run_args(&["--gpu-types", "NVIDIA H200"]),
            named_models(&["a"]),
        ),
        ("ref", run_args(&["--git-ref", "v1"]), named_models(&["a"])),
    ] {
        let db = Db::open(":memory:").unwrap();
        stored_sweep(
            &db,
            "run-1",
            &args,
            &named_models(&["a"]),
            &dead_owner(),
            None,
        );
        let (run, _) = resolve_run(
            &db,
            &FakePods::default(),
            &other,
            &models,
            "abc",
            Duration::ZERO,
        )
        .unwrap();
        assert_ne!(run.id, "run-1", "{case}");
        assert_eq!(
            db.run_status("run-1").unwrap().as_deref(),
            Some("sweeping"),
            "{case}"
        );
    }
}

const DIGEST: &str = "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

/// A mocked registry: it answers every tag with one digest, or refuses, and records what it was asked.
struct MockRegistry {
    answer: Result<&'static str, ImageResolveError>,
    asked: RefCell<Vec<String>>,
}

impl MockRegistry {
    fn resolving_to(digest: &'static str) -> Self {
        Self {
            answer: Ok(digest),
            asked: RefCell::default(),
        }
    }

    fn refusing() -> Self {
        Self {
            answer: Err(ImageResolveError::Unauthorized {
                context: "GET manifest".into(),
                detail: "denied".into(),
            }),
            asked: RefCell::default(),
        }
    }
}

impl DigestResolver for MockRegistry {
    fn resolve_digest(&self, image_tag: &str) -> Result<String, ImageResolveError> {
        self.asked.borrow_mut().push(image_tag.to_string());
        self.answer.clone().map(str::to_string)
    }
}

fn exec_args(image: &str) -> ExecArgs {
    let Command::Exec(args) = Cli::try_parse_from([
        "poot-orchestrator",
        "exec",
        "--budget-usd",
        "5",
        "--cmd",
        "true",
        "--image",
        image,
    ])
    .unwrap()
    .command
    else {
        panic!("`exec` parses to Command::Exec");
    };
    args
}

/// SC-002: `exec` resolves its image tag against the registry and creates the pod from the digest
/// reference; the run row records the digest reference too. Creating the pod from the tag records
/// `ghcr.io/kikijiki/poot-bench:latest` as the create call's image and this goes red.
#[test]
fn exec_resolves_its_image_and_creates_the_pod_from_the_digest() {
    let db = Db::open(":memory:").unwrap();
    let cloud = FakePods::default();
    let registry = MockRegistry::resolving_to(DIGEST);
    let tag = "ghcr.io/kikijiki/poot-bench:latest";
    let by_digest = format!("ghcr.io/kikijiki/poot-bench@{DIGEST}");

    let pod = acquire_exec_pod(
        &db,
        &cloud,
        &registry,
        &exec_args(tag),
        "exec-1",
        &no_warm_probe(),
        &HashMap::new(),
        Duration::ZERO,
    )
    .unwrap();

    assert_eq!(*registry.asked.borrow(), [tag]);
    assert_eq!(
        cloud.images.borrow().as_slice(),
        std::slice::from_ref(&by_digest)
    );
    let runs = db.recent_runs(10).unwrap();
    assert_eq!(runs.len(), 1);
    assert_eq!(runs[0].0.image, by_digest, "the run records what ran");
    assert_eq!(runs[0].0.pod_id.as_deref(), Some(pod.pod_id.as_str()));
}

/// `provision_pod` for `--cloud all` against `cloud` with the given clock; returns where the pod landed.
fn provision_all_on(
    cloud: &FakePods,
    max_price_per_hour: Option<f64>,
    clock: &FakeClock,
) -> Result<Placement> {
    let owner = Db::open(":memory:").unwrap().pod_owner_prefix().unwrap();
    let cfg = ProvisionCfg {
        cloud: CloudChoice::All,
        max_price_per_hour,
        give_up_after: Some(Duration::ZERO),
        ..provision_cfg(&owner, "run-1")
    };
    Ok(provision_pod(cloud, &cfg, &HashMap::new(), |_| {}, clock)?.placement)
}

fn provision_all(cloud: &FakePods, max_price_per_hour: Option<f64>) -> Result<Placement> {
    provision_all_on(cloud, max_price_per_hour, &FakeClock::default())
}

/// The `cloud` of every create request sent, in order.
fn sent_clouds(cloud: &FakePods) -> Vec<String> {
    cloud
        .bodies
        .borrow()
        .iter()
        .map(|b| b["cloud"].as_str().unwrap().to_string())
        .collect()
}

/// A catalog pricing `NVIDIA L40S` (the GPU `provision_cfg` rents) per GPU and cloud.
fn l40s_catalog(community: Option<f64>, secure: Option<f64>) -> GpuCatalog {
    GpuCatalog {
        gpus: vec![
            serde_json::from_value(serde_json::json!({
                "id": "NVIDIA L40S",
                "name": "L40S",
                "community": community.is_some(),
                "secure": secure.is_some(),
                "price": {"community": community, "secure": secure},
            }))
            .unwrap(),
        ],
    }
}

/// POOT-1326 SC-001: with `--cloud all` COMMUNITY (the cheaper cloud) is asked first, and when it has
/// stock SECURE is never asked. Mutation: put SECURE first in `CloudChoice::All.tiers()` -> red.
#[test]
fn cloud_all_asks_community_first_and_stops_there() {
    let cloud = FakePods::default();
    cloud.community_cost.set(Some(0.22));
    cloud.secure_cost.set(Some(0.50));

    let landed = provision_all(&cloud, None).unwrap();

    assert_eq!(sent_clouds(&cloud), ["COMMUNITY"]);
    assert_eq!(
        landed,
        Placement {
            cloud: CloudType::Community,
            cost_per_hr: Some(0.22)
        }
    );
    assert_eq!(landed.to_string(), "COMMUNITY 0.22 per hour");
}

/// POOT-1326 SC-002: `--cloud all` is not a RunPod value (v2 has no `ALL`: `cloud` takes one of the two): provisioning
/// sends COMMUNITY, and SECURE only after COMMUNITY has no capacity, and records the cloud and the price
/// the pod really landed at.
#[test]
fn cloud_all_falls_back_from_community_to_secure_on_the_wire() {
    let cloud = FakePods::default();
    cloud
        .refuse_community_with
        .replace(Some((400, NO_CAPACITY.into())));
    cloud.secure_cost.set(Some(2.49));

    let landed = provision_all(&cloud, None).unwrap();

    assert_eq!(sent_clouds(&cloud), ["COMMUNITY", "SECURE"]);
    assert_eq!(landed.to_string(), "SECURE 2.49 per hour");
    assert_eq!(cloud.ids().len(), 1);
}

/// POOT-1326 SC-003: the catalog prices COMMUNITY over the cap, so it is refused BEFORE any create: no
/// pod is made, billed or deleted, and SECURE (within the cap) is the only create. Mutation: skip the
/// catalog pre-check in `create_in_first_cloud` -> red (COMMUNITY is created and deleted first).
#[test]
fn the_catalog_refuses_an_over_cap_cloud_before_any_create() {
    let cloud = FakePods::default();
    *cloud.catalog.borrow_mut() = Some(l40s_catalog(Some(1.69), Some(0.5)));
    cloud.community_cost.set(Some(1.69));
    cloud.secure_cost.set(Some(0.5));

    let landed = provision_all(&cloud, Some(1.0)).unwrap();

    assert_eq!(
        sent_clouds(&cloud),
        ["SECURE"],
        "COMMUNITY was never created"
    );
    assert!(
        cloud.deleted.borrow().is_empty(),
        "nothing was created to delete"
    );
    assert_eq!(landed.to_string(), "SECURE 0.50 per hour");
    assert_eq!(cloud.catalog_reads.get(), 1);
}

/// The catalog price is per GPU: a two-GPU pod is priced at twice it against the cap.
#[test]
fn the_catalog_price_is_per_gpu_times_the_gpu_count() {
    let catalog = l40s_catalog(Some(0.6), Some(0.7));
    assert_eq!(
        catalog.price("NVIDIA L40S", CloudType::Community, 2),
        CatalogPrice::PerHour(1.2)
    );
    assert_eq!(
        catalog.price("NVIDIA_L40S", CloudType::Secure, 1),
        CatalogPrice::PerHour(0.7),
        "the catalog id spelling finds the type too"
    );
    assert_eq!(
        catalog.price("NVIDIA H100", CloudType::Secure, 1),
        CatalogPrice::Unlisted
    );
}

/// POOT-1326 SC-003: a catalog that omits the GPU type (or cannot be read) says nothing, so the price of
/// the created pod decides: the dear pod is deleted and the next cloud is tried. A clean answer from the
/// catalog is not needed for the cap to hold.
#[test]
fn without_a_catalog_price_the_created_pod_decides() {
    for catalog in [None, Some(GpuCatalog::default())] {
        let cloud = FakePods::default();
        *cloud.catalog.borrow_mut() = catalog;
        cloud.community_cost.set(Some(1.69));
        cloud.secure_cost.set(Some(0.5));

        let landed = provision_all(&cloud, Some(1.0)).unwrap();

        assert_eq!(sent_clouds(&cloud), ["COMMUNITY", "SECURE"]);
        assert_eq!(landed.cloud, CloudType::Secure);
        assert_eq!(
            *cloud.deleted.borrow(),
            ["fake-pod-1"],
            "the dear pod is gone"
        );
        assert_eq!(cloud.ids(), ["fake-pod-2"]);
    }
}

/// POOT-1326 SC-003: every cloud over the cap by the catalog creates nothing and waits (a capacity miss,
/// not an unrecoverable refusal), here until `give_up_after`, and the reason is the price cap.
#[test]
fn a_catalog_over_the_cap_everywhere_creates_nothing_and_waits() {
    let cloud = FakePods::default();
    *cloud.catalog.borrow_mut() = Some(l40s_catalog(Some(1.69), Some(2.49)));

    let err = provision_all(&cloud, Some(1.0)).unwrap_err();

    assert!(err.downcast_ref::<Cancelled>().is_some(), "{err:#}");
    assert!(format!("{err:#}").contains("price cap"), "{err:#}");
    assert_eq!(cloud.created.get(), 0);
}

/// POOT-1326 SC-003: when the created pod of every cloud is over the cap nothing is kept.
#[test]
fn max_price_over_every_created_pod_keeps_no_pod() {
    let cloud = FakePods::default();
    cloud.community_cost.set(Some(1.69));
    cloud.secure_cost.set(Some(2.49));

    let err = provision_all(&cloud, Some(1.0)).unwrap_err();

    assert!(err.downcast_ref::<Cancelled>().is_some(), "{err:#}");
    assert!(
        format!("{err:#}").contains("over --max-price-per-hour 1"),
        "{err:#}"
    );
    assert!(cloud.ids().is_empty(), "no over-cap pod is left billing");
}

/// A create response without a price is read once more for it (a pod read carries `cost`), and that price
/// decides.
#[test]
fn a_create_response_without_a_price_falls_back_to_reading_the_pod() {
    let cloud = FakePods::default();
    cloud.read_cost.set(Some(1.69));

    let err = provision_all(&cloud, Some(1.0)).unwrap_err();
    assert!(format!("{err:#}").contains("price cap"), "{err:#}");
    assert!(cloud.ids().is_empty(), "the read price was over the cap");

    cloud.read_cost.set(Some(0.5));
    let landed = provision_all(&cloud, Some(1.0)).unwrap();
    assert_eq!(landed.cost_per_hr, Some(0.5));
    assert_eq!(cloud.ids().len(), 1);
}

/// A pod whose price RunPod never reports is kept, never deleted for it: the cap cannot judge it.
#[test]
fn a_pod_with_no_price_anywhere_is_kept() {
    let cloud = FakePods::default();

    let landed = provision_all(&cloud, Some(1.0)).unwrap();

    assert_eq!(landed.cost_per_hr, None);
    assert_eq!(cloud.ids().len(), 1);
    assert!(cloud.deleted.borrow().is_empty());
}

/// POOT-1326: an over-cap pod RunPod will not delete does not abort the run: the delete is retried with
/// backoff (2, 4, 8 s), the run goes on in the next cloud, and the stray stays for `reap`.
#[test]
fn a_refused_delete_of_an_over_cap_pod_does_not_abort_the_run() {
    let cloud = FakePods::refusing_deletes();
    cloud.community_cost.set(Some(1.69));
    cloud.secure_cost.set(Some(0.5));
    let clock = FakeClock::default();

    let landed = provision_all_on(&cloud, Some(1.0), &clock).unwrap();

    assert_eq!(landed.cloud, CloudType::Secure);
    assert_eq!(
        cloud.ids(),
        ["fake-pod-1", "fake-pod-2"],
        "the stray is still there"
    );
    assert_eq!(
        *clock.sleeps.borrow(),
        [2, 4, 8].map(Duration::from_secs),
        "backoff between the four delete tries"
    );
}

/// POOT-1326 SC-002: a GPU type only one cloud offers is a capacity miss on the other, not an error: the
/// catalog says COMMUNITY does not offer it, so only SECURE is asked, and when SECURE has no capacity the
/// run waits (here until `give_up_after`) instead of failing as unrecoverable.
#[test]
fn a_type_only_one_cloud_offers_is_a_miss_on_the_other_not_an_error() {
    let cloud = FakePods::default();
    *cloud.catalog.borrow_mut() = Some(l40s_catalog(None, Some(0.5)));

    let landed = provision_all(&cloud, Some(5.0)).unwrap();
    assert_eq!(sent_clouds(&cloud), ["SECURE"]);
    assert_eq!(landed.cloud, CloudType::Secure);

    let none = FakePods::default();
    *none.catalog.borrow_mut() = Some(l40s_catalog(None, Some(0.5)));
    none.refuse_secure.set(true);
    let err = provision_all(&none, Some(5.0)).unwrap_err();
    assert!(err.downcast_ref::<Cancelled>().is_some(), "{err:#}");
    assert!(err.downcast_ref::<Unrecoverable>().is_none(), "{err:#}");
}

/// The wait line names the price cap when the last miss was one, and plain capacity otherwise.
#[test]
fn the_wait_line_says_price_cap_when_the_last_miss_was_one() {
    let cap: anyhow::Error = OverPriceCap {
        cloud: CloudType::Community,
        price: 1.69,
        max: 1.0,
        pod_id: None,
    }
    .into();
    let line = |last: &anyhow::Error| {
        wait_line(
            last,
            &["NVIDIA L40S"],
            Duration::from_secs(20),
            1,
            Duration::ZERO,
        )
    };
    assert!(
        line(&cap).starts_with("no price cap (--max-price-per-hour 1) for any of NVIDIA L40S"),
        "{}",
        line(&cap)
    );
    assert!(line(&anyhow!("no SECURE capacity")).starts_with("no capacity for any of"));
}

/// POOT-1326: a capped `run` end to end through `provision`: the dear COMMUNITY pod is refused, the SECURE
/// pod lands, and the `pods` record keeps its cloud and price.
#[test]
fn a_capped_run_records_the_pod_it_kept_with_its_cloud_and_price() {
    let db = Db::open(":memory:").unwrap();
    let cloud = FakePods::default();
    cloud.community_cost.set(Some(1.69));
    cloud.secure_cost.set(Some(0.5));
    let args = run_args(&["--cloud", "all", "--max-price-per-hour", "1.0"]);
    stored_sweep(&db, "run-1", &args, &[], &live_owner(), None);

    let (pod_id, _, _) = provision(
        &Recorded {
            pods: &cloud,
            db: &db,
        },
        &args,
        "ssh-ed25519 AAAA",
        "run-1",
        &db,
        &FakeClock::default(),
        Duration::ZERO,
    )
    .unwrap();

    let record = db.pod_record(&pod_id).unwrap().expect("pod recorded");
    assert_eq!(
        (record.cloud.as_str(), record.cost_per_hr),
        ("SECURE", Some(0.5))
    );
    assert_eq!(cloud.ids(), [pod_id]);
}

/// POOT-1326: a capped `exec` end to end through `acquire_exec_pod`: the pod is refused above the cap,
/// the kept one is recorded with its cloud and price and held busy by the exec run, and finishing the
/// exec marks the record terminated.
#[test]
fn a_capped_exec_records_its_pod_cloud_and_price() {
    let db = Db::open(":memory:").unwrap();
    let cloud = FakePods::default();
    cloud.community_cost.set(Some(1.69));
    cloud.secure_cost.set(Some(0.5));
    let a = exec_args_with(&[
        "--cmd",
        "true",
        "--cloud",
        "all",
        "--max-price-per-hour",
        "1.0",
    ]);

    let pod = acquire_exec_pod(
        &db,
        &Recorded {
            pods: &cloud,
            db: &db,
        },
        &MockRegistry::resolving_to(DIGEST),
        &a,
        "exec-1",
        &no_warm_probe(),
        &HashMap::new(),
        Duration::ZERO,
    )
    .unwrap();

    let record = db
        .pod_record(&pod.pod_id)
        .unwrap()
        .expect("exec pod recorded");
    assert_eq!(
        (record.cloud.as_str(), record.cost_per_hr),
        ("SECURE", Some(0.5))
    );
    assert_eq!(record.status, "busy");
    assert_eq!(record.current_run.as_deref(), Some("exec-1"));
    assert_eq!(
        *cloud.deleted.borrow(),
        ["fake-pod-1"],
        "the dear pod was refused"
    );

    finish_exec_pod(&db, &cloud, "exec-1", &pod.pod_id, "done").unwrap();
    assert_eq!(
        db.pod_record(&pod.pod_id).unwrap().unwrap().status,
        "terminated"
    );
}

/// POOT-1326: `--max-price-per-hour` also holds for reuse: an idle pod whose recorded price is over the
/// cap is not adopted (a fresh pod is provisioned), and an explicit `--reuse-pod` of it is refused. A pod
/// within the cap, or with no recorded price, is adopted. Mutation: skip the adoption cap check in
/// `resolve_run` -> red.
#[test]
fn reuse_cannot_bypass_the_price_cap() {
    let image = run_args(&[]).image;
    let reuse = |cost: Option<f64>, extra: &[&str]| {
        let db = Db::open(":memory:").unwrap();
        db.create_pod_record("pod-warm", "H100", "SECURE", cost, &image)
            .unwrap();
        db.set_pod_endpoint("pod-warm", "1.2.3.4", 40022).unwrap();
        db.set_pod_status("pod-warm", "idle").unwrap();
        let cloud = FakePods::default();
        cloud.seed("pod-warm", "poot-orch-x-old-a1", true);
        let mut argv = vec!["--max-price-per-hour", "1.0"];
        argv.extend_from_slice(extra);
        resolve_run(
            &db,
            &cloud,
            &run_args(&argv),
            &named_models(&["m"]),
            "abc",
            Duration::ZERO,
        )
        .map(|(_, endpoint)| endpoint.is_some())
    };

    assert!(!reuse(Some(2.0), &[]).unwrap(), "over the cap: not adopted");
    let err = reuse(Some(2.0), &["--reuse-pod", "pod-warm"]).unwrap_err();
    assert!(err.downcast_ref::<Unrecoverable>().is_some(), "{err:#}");
    assert!(
        format!("{err:#}").contains("over --max-price-per-hour"),
        "{err:#}"
    );
    assert!(reuse(Some(0.5), &[]).unwrap(), "within the cap: adopted");
    assert!(reuse(None, &[]).unwrap(), "no recorded price: adopted");
}

/// POOT-1326: a kept-warm exec pod over the cap is not reused by `exec`: a fresh pod is created and the
/// warm one is left alone until it expires. Mutation: drop the `warm_pod_over_cap` arm in
/// `acquire_exec_pod` -> red (the exec tries to reach the warm pod's SSH).
#[test]
fn a_warm_exec_pod_over_the_cap_is_not_reused() {
    let image = format!("ghcr.io/kikijiki/poot-bench@{DIGEST}");
    let db = Db::open(":memory:").unwrap();
    let mut warm = exec_run("exec-warm");
    warm.image = image.clone();
    warm.status = "running".into();
    db.create_run_with_owner(&warm, Some(&ExecOwner::current().unwrap()))
        .unwrap();
    db.set_pod("exec-warm", "pod-warm", Some("1.2.3.4"), Some(40000))
        .unwrap();
    db.set_warm("exec-warm", &crate::clock::iso_in_minutes(30))
        .unwrap();
    db.create_pod_record("pod-warm", "H100", "SECURE", Some(2.0), &image)
        .unwrap();
    let cloud = FakePods::default();
    cloud.seed("pod-warm", "poot-orch-x-exec-warm-a1", true);
    let a = exec_args_with(&["--cmd", "true", "--max-price-per-hour", "1.0"]);

    let pod = acquire_exec_pod(
        &db,
        &cloud,
        &MockRegistry::resolving_to(DIGEST),
        &a,
        "exec-1",
        &no_warm_probe(),
        &HashMap::new(),
        Duration::ZERO,
    )
    .unwrap();

    assert_ne!(pod.pod_id, "pod-warm");
    assert_eq!(cloud.created.get(), 1);
    assert!(
        cloud.deleted.borrow().is_empty(),
        "the warm pod is left alone"
    );
}

/// A finished run is only DONE when every requested model has all its valid sets: the qwen3-4b run ended
/// DONE with 0 of 15. The summary names each short model with its valid and requested counts; a set recorded as
/// failed is not valid. Mutation: count `local_failed_set` as valid and the first model drops out of the line.
#[test]
fn a_model_with_no_valid_sets_makes_the_run_incomplete() {
    let db = Db::open(":memory:").unwrap();
    let args = run_args(&["--repeats", "3"]);
    let models = named_models(&["qwen3-4b", "qwen3-0.6b", "gemma"]);
    let run = Run {
        repeats: 3,
        ..requested_run(&args, &models, "abc", "run-1".into())
    };
    db.create_run_with_owner(&run, Some(&live_owner())).unwrap();
    let (scratch, results) = scratch_results("incomplete");
    for m in &models {
        let dirs = run.model_snapshot_dirs(&sweep_run_id(&db, &run, &m.id).unwrap());
        for (n, dir) in dirs.iter().enumerate() {
            let valid = m.id == "gemma" || (m.id == "qwen3-0.6b" && n == 0);
            if valid {
                let name = gather::canonical_dir(dir, Some("NVIDIA GeForce RTX 3090")).unwrap();
                std::fs::create_dir_all(results.join(&name)).unwrap();
                std::fs::write(
                    results.join(&name).join("env.json"),
                    r#"{"gpu_name":"NVIDIA GeForce RTX 3090"}"#,
                )
                .unwrap();
                for file in ["results.jsonl", "report.md"] {
                    std::fs::write(results.join(&name).join(file), "x").unwrap();
                }
            } else {
                heal::record_failed_cell(&results, dir, &m.id, "decode-curve", "setup failed")
                    .unwrap();
            }
        }
    }

    let summary = incomplete_models(&run, &models, &results, &db).unwrap();

    assert_eq!(summary.as_deref(), Some("qwen3-4b 0/3, qwen3-0.6b 1/3"));
    std::fs::remove_dir_all(&scratch).unwrap();
}

/// A `LiveRun` over an in-memory db with `models` set up, holding no pod (so replacing it calls no API).
fn with_live_run<R>(models: &[&str], f: impl FnOnce(&mut LiveRun<'_>, &Db) -> R) -> R {
    let db = Db::open(":memory:").unwrap();
    let args = run_args(&[]);
    let models = named_models(models);
    let run = requested_run(&args, &models, "abc", "run-1".into());
    db.create_run_with_owner(&run, Some(&live_owner())).unwrap();
    for m in &models {
        db.set_model_setup(&run.id, &m.id, true).unwrap();
    }
    let rp = SpendGuard::new(
        RunPod::with_base("key".into(), "http://127.0.0.1:1").unwrap(),
        &db,
        args.spend
            .policy(args.max_price_per_hour, Duration::from_secs(3600))
            .unwrap(),
        SpendLimits::STANDARD,
        now_secs,
    );
    let scratch = Scratch::new("live").unwrap();
    let cursor = Cursor::default();
    let mut live = LiveRun {
        db: &db,
        rp: &rp,
        run: &run,
        models: &models,
        scratch: &scratch,
        a: &args,
        endpoint: None,
        cursor: &cursor,
        clock: SystemClock::start(),
    };
    f(&mut live, &db)
}

/// POOT-1351: a replaced pod has none of the models, so every model's setup is done again (the qwen3-4b run
/// kept `setup_done` across the replacement and swept 15 repeats without the model). Mutation: drop the loop
/// in `LiveRun::discard_pod` and both flags stay set.
#[test]
fn replacing_a_pod_rearms_the_setup_of_every_model() {
    with_live_run(&["qwen3-4b", "qwen3-0.6b"], |live, db| {
        live.discard_pod(Replacement::Lost);

        for model in ["qwen3-4b", "qwen3-0.6b"] {
            assert!(
                !db.model_state("run-1", model).unwrap().setup_done,
                "{model}"
            );
        }
    });
}

/// POOT-1351: the dashboard says why a pod is being replaced; a host fault reads 'host fault, replaced'.
/// Mutation: map `Replacement::HostFault` to the lost-pod status and the second assertion goes red.
#[test]
fn the_stored_status_says_whether_the_pod_was_lost_or_had_a_host_fault() {
    with_live_run(&["m"], |live, db| {
        live.discard_pod(Replacement::HostFault);
        assert_eq!(
            db.run_status("run-1").unwrap().as_deref(),
            Some("provisioning (host fault, replaced)")
        );
        live.discard_pod(Replacement::Lost);
        assert_eq!(
            db.run_status("run-1").unwrap().as_deref(),
            Some("provisioning (replacing a lost pod)")
        );
    });
}

/// POOT-1351: setting a model up again clears its flag, so the next attempt fetches it.
#[test]
fn resetting_a_models_setup_clears_its_flag() {
    with_live_run(&["a", "b"], |live, db| {
        live.reset_setup(Some("a")).unwrap();

        assert!(!db.model_state("run-1", "a").unwrap().setup_done);
        assert!(
            db.model_state("run-1", "b").unwrap().setup_done,
            "only that model"
        );
    });
}

/// Setting a model up again stops that model's sweep session and removes its log: the log's absence is what makes
/// the next attempt start the sweep (a stale `SWEEP_EXIT=0` would read as done). Mutation: kill another
/// model's session name and the assertion goes red.
#[test]
fn stopping_a_sweep_kills_its_tmux_session_and_drops_its_log() {
    assert_eq!(
        stop_sweep_command("qwen3-0.6b"),
        "tmux kill-session -t sweep_qwen3_0_6b 2>/dev/null; rm -f /tmp/sweep-qwen3-0.6b.log"
    );
}

/// A pod that answers the commands it is given, listing a GPU or not, remembering what it was asked.
struct ScriptedPod {
    has_gpu: bool,
    asked: RefCell<Vec<String>>,
}

impl gather::PodFiles for ScriptedPod {
    fn ssh(&self, cmd: &str) -> Result<ssh::Run> {
        self.asked.borrow_mut().push(cmd.to_string());
        let listing = cmd.contains("nvidia-smi -L");
        Ok(ssh::Run {
            code: i32::from(listing && !self.has_gpu),
            stdout: String::new(),
            stderr: String::new(),
        })
    }
    fn scp_down(&self, _: &str, _: &str) -> Result<()> {
        unreachable!("no copy")
    }
}

/// POOT-1351: a dead GPU is caught before a repeat starts: the sweep is not launched on a pod that lists no
/// GPU, and is launched (after the probe) on one that does. Mutation: remove `heal::require_gpu` from
/// `start_sweep` and the dead pod is handed the tmux launch.
#[test]
fn a_sweep_is_not_started_on_a_pod_without_a_gpu() {
    let dead = ScriptedPod {
        has_gpu: false,
        asked: RefCell::new(Vec::new()),
    };
    let error = start_sweep(&dead, "sweep_m", "/tmp/sweep-m.log", "run-sweep").unwrap_err();
    assert!(error.downcast_ref::<HostFault>().is_some(), "{error:#}");
    assert!(
        dead.asked
            .borrow()
            .iter()
            .all(|c| !c.contains("tmux new-session")),
        "{:?}",
        dead.asked
    );

    let live = ScriptedPod {
        has_gpu: true,
        asked: RefCell::new(Vec::new()),
    };
    start_sweep(&live, "sweep_m", "/tmp/sweep-m.log", "run-sweep").unwrap();
    let asked = live.asked.borrow();
    assert!(asked[0].contains("nvidia-smi -L"), "{asked:?}");
    assert!(
        asked[1].contains("tmux new-session -d -s sweep_m"),
        "{asked:?}"
    );
}

/// POOT-1351: while a sweep runs, every periodic gather also checks the GPU is still there.
/// Mutation: drop the probe from `gather_and_probe` and a pod that lost its GPU passes.
#[test]
fn the_periodic_gather_step_faults_a_pod_that_lost_its_gpu() {
    let dead = ScriptedPod {
        has_gpu: false,
        asked: RefCell::new(Vec::new()),
    };
    // No set is complete on the fake pod, so the gather itself copies nothing.
    let error = gather_and_probe(&dead, &[]).unwrap_err();
    assert!(error.downcast_ref::<HostFault>().is_some(), "{error:#}");
}

/// A db holding exec `exec-warm`'s kept-warm pod `pod-warm` (inside its window) and, when `listed`, RunPod
/// listing it.
fn warm_pod_fixture(listed: bool) -> (Db, FakePods, String) {
    let image = format!("ghcr.io/kikijiki/poot-bench@{DIGEST}");
    let db = Db::open(":memory:").unwrap();
    let mut warm = exec_run("exec-warm");
    warm.image = image.clone();
    warm.status = "running".into();
    db.create_run_with_owner(&warm, Some(&ExecOwner::current().unwrap()))
        .unwrap();
    db.set_pod("exec-warm", "pod-warm", Some("1.2.3.4"), Some(40000))
        .unwrap();
    db.set_warm("exec-warm", &crate::clock::iso_in_minutes(30))
        .unwrap();
    db.create_pod_record("pod-warm", "H100", "SECURE", None, &image)
        .unwrap();
    let cloud = FakePods::default();
    if listed {
        cloud.seed("pod-warm", "poot-orch-x-exec-warm-a1", true);
    }
    (db, cloud, image)
}

/// `exec` with a warm probe that answers per `answers` (true = ssh answered), counting the attempts.
fn exec_with_probe(db: &Db, cloud: &FakePods, answers: &[bool]) -> (ExecPod, usize) {
    let attempts = std::cell::Cell::new(0usize);
    let reachable = |_: &str, _: u16| {
        let n = attempts.get();
        attempts.set(n + 1);
        answers.get(n).copied().unwrap_or(false)
    };
    let pod = acquire_exec_pod(
        db,
        cloud,
        &MockRegistry::resolving_to(DIGEST),
        &exec_args_with(&["--cmd", "true"]),
        "exec-1",
        &WarmProbe {
            reachable: &reachable,
            pause: Duration::ZERO,
        },
        &HashMap::new(),
        Duration::ZERO,
    )
    .unwrap();
    (pod, attempts.get())
}

/// POOT-1350: another job's warm pod that looks unreachable (RunPod lists it, ssh never answers) is neither
/// adopted nor deleted: the exec creates its own pod and the warm pod stays warm for its owner's window.
/// Mutation: delete the pod in the `Unresponsive` arm of `acquire_exec_pod` and `deleted` is not empty.
#[test]
fn an_unreachable_looking_warm_pod_of_another_job_is_left_alone() {
    let (db, cloud, _) = warm_pod_fixture(true);

    let (pod, attempts) = exec_with_probe(&db, &cloud, &[]);

    assert_ne!(pod.pod_id, "pod-warm");
    assert_eq!(cloud.created.get(), 1, "its own pod");
    assert_eq!(attempts, 4, "four probes before it counts as not answering");
    assert!(cloud.deleted.borrow().is_empty(), "{:?}", cloud.deleted);
    assert!(
        !db.find_warm_execs(&format!("ghcr.io/kikijiki/poot-bench@{DIGEST}"))
            .unwrap()
            .is_empty(),
        "still kept warm for its owner"
    );
}

/// POOT-1350: one failed ssh probe is a busy host, not a dead pod: the next answer adopts it.
/// Mutation: `WARM_PROBES = 1` -> a fresh pod is created and the warm one is not adopted.
#[test]
fn one_failed_ssh_probe_does_not_make_a_warm_pod_unreachable() {
    let (db, cloud, _) = warm_pod_fixture(true);

    let (pod, attempts) = exec_with_probe(&db, &cloud, &[false, true]);

    assert_eq!(pod.pod_id, "pod-warm");
    assert_eq!(attempts, 2);
    assert_eq!(cloud.created.get(), 0);
    assert!(cloud.deleted.borrow().is_empty());
}

/// POOT-1350 (the c1337 case): the kept pod is already gone from RunPod. The exec closes the record, issues no
/// delete for a pod it does not need to touch, and provisions its own. Mutation: delete in the `Gone` arm and
/// `deleted` lists `pod-warm`.
#[test]
fn a_warm_pod_runpod_no_longer_lists_is_closed_without_a_delete() {
    let (db, cloud, image) = warm_pod_fixture(false);

    let (pod, attempts) = exec_with_probe(&db, &cloud, &[]);

    assert_ne!(pod.pod_id, "pod-warm");
    assert_eq!(attempts, 0, "no ssh to a pod RunPod says is gone");
    assert!(cloud.deleted.borrow().is_empty(), "{:?}", cloud.deleted);
    assert!(
        db.find_warm_execs(&image).unwrap().is_empty(),
        "no longer adoptable"
    );
    assert_eq!(
        db.pod_record("pod-warm").unwrap().unwrap().status,
        "terminated"
    );
}

/// Another kept-warm exec `run` for the fixture's image, holding `pod` at `host`, kept warm for 30 minutes.
/// `updated` orders it: the larger sorts newer.
fn add_warm_pod(db: &Db, cloud: &FakePods, run: &str, pod: &str, host: &str, listed: bool) {
    let image = format!("ghcr.io/kikijiki/poot-bench@{DIGEST}");
    let mut warm = exec_run(run);
    warm.image = image.clone();
    warm.status = "running".into();
    db.create_run_with_owner(&warm, Some(&ExecOwner::current().unwrap()))
        .unwrap();
    db.set_pod(run, pod, Some(host), Some(40000)).unwrap();
    db.set_warm(run, &crate::clock::iso_in_minutes(30)).unwrap();
    db.create_pod_record(pod, "H100", "SECURE", None, &image)
        .unwrap();
    if listed {
        cloud.seed(pod, &format!("poot-orch-x-{run}-a1"), true);
    }
}

/// `exec` whose warm probe answers only for the hosts in `reachable`, counting the attempts per host.
fn exec_probing_hosts(
    db: &Db,
    cloud: &FakePods,
    exec_id: &str,
    reachable: &[&str],
) -> (ExecPod, Vec<String>) {
    let probed = RefCell::new(Vec::new());
    let probe = |host: &str, _: u16| {
        probed.borrow_mut().push(host.to_string());
        reachable.contains(&host)
    };
    let pod = acquire_exec_pod(
        db,
        cloud,
        &MockRegistry::resolving_to(DIGEST),
        &exec_args_with(&["--cmd", "true"]),
        exec_id,
        &WarmProbe {
            reachable: &probe,
            pause: Duration::ZERO,
        },
        &HashMap::new(),
        Duration::ZERO,
    )
    .unwrap();
    (pod, probed.into_inner())
}

/// Two concurrent execs, one pod each. Exec 1 is RUNNING on a pod RunPod lists whose ssh looks dead; exec 2
/// provisions its own pod without probing, adopting or deleting exec 1's, and a `reap` keeps both. Mutation:
/// let `find_warm_execs` return running rows and exec 2 reaches the panicking probe.
#[test]
fn a_second_exec_never_touches_the_first_execs_running_pod() {
    let image = format!("ghcr.io/kikijiki/poot-bench@{DIGEST}");
    let db = Db::open(":memory:").unwrap();
    let cloud = FakePods::default();
    let mut first = exec_run("exec-first");
    first.image = image.clone();
    first.status = "running".into();
    db.create_run_with_owner(&first, Some(&ExecOwner::current().unwrap()))
        .unwrap();
    db.set_pod("exec-first", "pod-first", Some("10.0.0.1"), Some(40000))
        .unwrap();
    db.create_pod_record("pod-first", "H100", "SECURE", None, &image)
        .unwrap();
    db.assign_pod("pod-first", "exec-first").unwrap();
    cloud.seed(
        "pod-first",
        &db.pod_owner_prefix().unwrap().intent_name(1),
        true,
    );

    let second = acquire_exec_pod(
        &db,
        &cloud,
        &MockRegistry::resolving_to(DIGEST),
        &exec_args_with(&["--cmd", "true"]),
        "exec-2",
        &no_warm_probe(),
        &HashMap::new(),
        Duration::ZERO,
    )
    .unwrap();
    let reaped = reap(&db, &cloud, false).unwrap();

    assert_ne!(second.pod_id, "pod-first");
    assert_eq!(cloud.created.get(), 1, "exec 2 has its own pod");
    assert_eq!(reaped, 0, "reap keeps both execs' pods");
    assert!(cloud.deleted.borrow().is_empty(), "{:?}", cloud.deleted);
    let row = db.pod_record("pod-first").unwrap().unwrap();
    assert_eq!(
        (row.status.as_str(), row.current_run.as_deref()),
        ("busy", Some("exec-first"))
    );
    assert_eq!(
        db.run_status("exec-first").unwrap().as_deref(),
        Some("running")
    );
}

/// One stuck newest warm pod does not hide an older reachable one: the newest is probed and left alone, the
/// older is adopted. Mutation: take only the first candidate and a fresh pod is created.
#[test]
fn a_stuck_newest_warm_pod_does_not_hide_an_older_reachable_one() {
    let (db, cloud, _) = warm_pod_fixture(true);
    add_warm_pod(&db, &cloud, "exec-newer", "pod-stuck", "9.9.9.9", true);
    // `updated_at` has second resolution: make the stuck pod unambiguously the newest.
    db.set_warm("exec-newer", &crate::clock::iso_in_minutes(31))
        .unwrap();

    let (pod, probed) = exec_probing_hosts(&db, &cloud, "exec-1", &["1.2.3.4"]);

    assert_eq!(pod.pod_id, "pod-warm", "the older one is adopted");
    assert_eq!(cloud.created.get(), 0);
    assert!(cloud.deleted.borrow().is_empty());
    assert_eq!(probed.iter().filter(|h| *h == "9.9.9.9").count(), 4);
}

/// An unresponsive warm pod is recorded as missed: the next exec does not spend another probe round on it.
/// Mutation: skip the `missed_recently` check and the second exec probes it four more times.
#[test]
fn an_unresponsive_warm_pod_is_not_probed_again_within_the_miss_window() {
    let (db, cloud, _) = warm_pod_fixture(true);

    let (_, first) = exec_probing_hosts(&db, &cloud, "exec-1", &[]);
    let (_, second) = exec_probing_hosts(&db, &cloud, "exec-2", &[]);

    assert_eq!(first.len(), 4);
    assert!(second.is_empty(), "no probes the second time: {second:?}");
    assert_eq!(
        db.pod_record("pod-warm").unwrap().unwrap().status,
        "unresponsive"
    );
    assert!(cloud.deleted.borrow().is_empty());
}

/// A pod RunPod lists as running but without an ssh endpoint cannot be adopted. It still exists, so unlike a gone
/// one its record stays warm, and its window ends it. Mutation: close the record in the `NoEndpoint` arm and no
/// pass deletes the pod at the end of its window.
#[test]
fn a_warm_pod_without_an_ssh_endpoint_is_distinguished_from_a_gone_one() {
    let (db, cloud, _) = warm_pod_fixture(false);
    cloud.seed("pod-warm", "poot-orch-x-exec-warm-a1", false);

    let (pod, probed) = exec_probing_hosts(&db, &cloud, "exec-1", &[]);

    assert_ne!(pod.pod_id, "pod-warm");
    assert!(probed.is_empty(), "no ssh to a pod with no endpoint");
    assert!(cloud.deleted.borrow().is_empty());
    assert_eq!(db.run_status("exec-warm").unwrap().as_deref(), Some("warm"));
    assert_eq!(
        judge_warm_pod(
            &cloud,
            &WarmExec {
                run_id: "exec-warm".into(),
                image: String::new(),
                pod_id: "pod-warm".into(),
                host: "1.2.3.4".into(),
                port: 40000,
                warm_until: String::new(),
            },
            &no_warm_probe()
        ),
        WarmVerdict::NoEndpoint
    );
}

/// A pod that reports `ERROR` (or exited or was deleted) never publishes an endpoint: the wait fails at once
/// with the status instead of polling out its timeout, while a pod still `STARTING` keeps being polled until
/// its endpoint appears. Mutation: drop the status arm of `wait_for_ssh_endpoint` and the ERROR row runs to
/// its two-second timeout, then fails with "no SSH endpoint within" instead of naming the status.
#[test]
fn the_ssh_wait_stops_at_once_on_a_pod_that_cannot_come_up() {
    let read = |status: &'static str| {
        move |_: &str| -> Result<Pod> {
            Ok(serde_json::from_str(&format!(r#"{{"id":"p","status":"{status}"}}"#)).unwrap())
        }
    };
    for status in ["ERROR", "EXITED", "TERMINATED"] {
        let err = wait_for_ssh_endpoint(
            read(status),
            "p",
            Duration::from_secs(2),
            Duration::ZERO,
            &FakeClock::default(),
        )
        .unwrap_err();
        assert!(
            format!("{err:#}").contains(&format!("pod p is {status}")),
            "{status}: {err:#}"
        );
    }

    let mut reads = 0;
    let endpoint = wait_for_ssh_endpoint(
        |_| {
            reads += 1;
            let json = if reads < 3 {
                r#"{"id":"p","status":"STARTING"}"#
            } else {
                r#"{"id":"p","status":"RUNNING","ssh":{"proxy":null,"direct":{"host":"9.9.9.9","port":41000}}}"#
            };
            Ok(serde_json::from_str(json).unwrap())
        },
        "p",
        Duration::from_secs(3600),
        Duration::ZERO,
        &FakeClock::default(),
    )
    .unwrap();
    assert_eq!(endpoint, ("9.9.9.9".to_string(), 41000));
}

/// `--max-price-per-hour` takes a positive finite number and nothing else.
#[test]
fn max_price_flag_parses_positive_numbers_only() {
    let parse = |v: &str| {
        Cli::try_parse_from([
            "poot-orchestrator",
            "exec",
            "--budget-usd",
            "5",
            "--cmd",
            "true",
            "--max-price-per-hour",
            v,
        ])
    };
    let Command::Exec(args) = parse("0.5").unwrap().command else {
        panic!("not exec");
    };
    assert_eq!(args.max_price_per_hour, Some(0.5));
    for bad in ["0", "-1", "abc", "inf", "NaN"] {
        assert!(parse(bad).is_err(), "{bad} must be refused");
    }
}

/// A single-cloud choice does not fall back: a refused SECURE stays refused.
#[test]
fn cloud_secure_does_not_fall_back_to_community() {
    let owner = Db::open(":memory:").unwrap().pod_owner_prefix().unwrap();
    let cloud = FakePods::default();
    cloud.refuse_secure.set(true);

    let cfg = ProvisionCfg {
        give_up_after: Some(Duration::ZERO),
        ..provision_cfg(&owner, "run-1")
    };
    let err =
        provision_pod(&cloud, &cfg, &HashMap::new(), |_| {}, &FakeClock::default()).unwrap_err();

    assert!(format!("{err:#}").contains("no SECURE capacity"), "{err:#}");
    assert_eq!(cloud.bodies.borrow().len(), 1);
}

/// `--cloud` accepts the three choices in any case and rejects anything else at parse time.
#[test]
fn cloud_flag_parses_the_three_choices_and_nothing_else() {
    let parse = |v: &str| {
        Cli::try_parse_from([
            "poot-orchestrator",
            "exec",
            "--budget-usd",
            "5",
            "--cmd",
            "true",
            "--cloud",
            v,
        ])
    };
    for (arg, want) in [
        ("ALL", CloudChoice::All),
        ("all", CloudChoice::All),
        ("SECURE", CloudChoice::Secure),
        ("community", CloudChoice::Community),
    ] {
        let Command::Exec(a) = parse(arg).unwrap().command else {
            panic!("exec");
        };
        assert_eq!(a.cloud, want, "{arg}");
    }
    assert!(parse("ANY").is_err());
}

/// A registry that will not resolve the tag stops `exec` before the run row or any pod exists.
#[test]
fn exec_creates_nothing_when_its_image_cannot_be_pinned() {
    let db = Db::open(":memory:").unwrap();
    let cloud = FakePods::default();

    let err = acquire_exec_pod(
        &db,
        &cloud,
        &MockRegistry::refusing(),
        &exec_args("ghcr.io/kikijiki/poot-bench:latest"),
        "exec-1",
        &no_warm_probe(),
        &HashMap::new(),
        Duration::ZERO,
    )
    .map(|_| ())
    .unwrap_err();

    assert!(format!("{err:#}").contains("denied"), "{err:#}");
    assert_eq!(cloud.created.get(), 0, "no pod was created");
    assert!(db.recent_runs(10).unwrap().is_empty(), "no run row");
}

/// The sweep arms the same pod-side TTL, sized from its own budget: every model's repeats at the full
/// sweep timeout plus the margin. A sweep that skips `ready_pod` leaks its pod when killed.
#[test]
fn the_sweep_pod_ttl_covers_its_budget_and_is_armed_first() {
    let Command::Run(a) = Cli::try_parse_from([
        "poot-orchestrator",
        "run",
        "--budget-usd",
        "5",
        "--sweep-timeout-s",
        "600",
        "--repeats",
        "2",
    ])
    .unwrap()
    .command
    else {
        panic!("`run` parses to Command::Run");
    };
    let ttl = sweep_pod_ttl(&a, 3);
    assert_eq!(ttl, Duration::from_secs(600 * 2 * 3) + POD_TTL_MARGIN);

    let pod = LocalPod::new(0);
    let db = Db::open(":memory:").unwrap();
    let before = now_secs();
    let deadline_unix = ready_pod(&db, "pod-1", &pod, Duration::from_secs(1), ttl).unwrap();
    let after = now_secs();
    assert!(
        (before + ttl.as_secs() as i64..=after + ttl.as_secs() as i64).contains(&deadline_unix),
        "deadline_unix={deadline_unix}, expected in [{}, {}]",
        before + ttl.as_secs() as i64,
        after + ttl.as_secs() as i64
    );
    assert_eq!(
        pod.commands(),
        [crate::shell::write_deadline_command(Timestamp::from_secs(
            deadline_unix
        ))]
    );
}

/// The signal handler and the main thread can both delete the pod; the second delete of a pod
/// RunPod already removed is tolerated and the run still ends terminal.
#[test]
fn a_second_delete_after_signal_teardown_is_tolerated() {
    let db = Db::open(":memory:").unwrap();
    db.create_run(&exec_run("exec-1")).unwrap();
    db.set_pod("exec-1", "pod-1", None, None).unwrap();
    let pods = SharedPods::default();
    exec_signal_teardown(&db, &pods, "exec-1", false).unwrap();
    finish_exec_pod(&db, &pods, "exec-1", "pod-1", "failed").unwrap();
    assert_eq!(*pods.deleted.lock().unwrap(), ["pod-1", "pod-1"]);
    assert_eq!(db.run_status("exec-1").unwrap().as_deref(), Some("failed"));
}

/// A scratch directory and what is in it are gone when it is dropped.
#[test]
fn scratch_is_removed_on_drop() {
    let scratch = Scratch::new("drop").unwrap();
    let dir = scratch.path().to_path_buf();
    std::fs::write(scratch.known_hosts(), "x").unwrap();
    assert!(dir.join("known_hosts").exists());
    drop(scratch);
    assert!(!dir.exists());
}

/// A warm probe for tests that never reach a warm pod's ssh.
fn no_warm_probe() -> WarmProbe<'static> {
    fn never_reached(_: &str, _: u16) -> bool {
        panic!("this test never probes a warm pod over ssh")
    }
    WarmProbe {
        reachable: &never_reached,
        pause: Duration::ZERO,
    }
}

fn exec_args_with(extra: &[&str]) -> ExecArgs {
    let argv = [
        "poot-orchestrator",
        "exec",
        "--budget-usd",
        "5",
        "--max-burn-usd-per-hour",
        "5",
    ]
    .into_iter()
    .chain(extra.iter().copied());
    let Command::Exec(args) = Cli::try_parse_from(argv).unwrap().command else {
        panic!("`exec` parses to Command::Exec");
    };
    args
}

/// A pod that is a local directory: remote commands run in a local `sh` with `/root/` rewritten to
/// the sandbox, through the production deadline path ([`ssh::output_until`]). Its `bin/` comes first
/// on `PATH`. Arming the pod-side TTL is recorded but not run: it would call RunPod.
struct LocalPod {
    dir: PathBuf,
    commands: std::sync::Mutex<Vec<String>>,
    /// How many more times arming the pod-side TTL succeeds.
    ttl_arms: std::sync::atomic::AtomicU32,
}

impl LocalPod {
    fn new(patchelf_exit: i32) -> LocalPod {
        use std::os::unix::fs::PermissionsExt;
        let dir = unique_temp_dir("pod");
        std::fs::create_dir(dir.join("bin")).unwrap();
        let patchelf = dir.join("bin/patchelf");
        std::fs::write(
            &patchelf,
            format!(
                "#!/bin/sh\necho 'patchelf: fake rc {patchelf_exit}' >&2\nexit {patchelf_exit}\n"
            ),
        )
        .unwrap();
        std::fs::set_permissions(&patchelf, std::fs::Permissions::from_mode(0o755)).unwrap();
        LocalPod {
            dir,
            commands: Default::default(),
            ttl_arms: u32::MAX.into(),
        }
    }

    /// A pod on which only the first timer, the one armed at the start, can be armed.
    fn arming_only_once() -> LocalPod {
        let pod = LocalPod::new(0);
        pod.ttl_arms.store(1, std::sync::atomic::Ordering::SeqCst);
        pod
    }

    fn sandboxed(&self, text: &str) -> String {
        text.replace("/root/", &format!("{}/", self.dir.display()))
    }

    fn commands(&self) -> Vec<String> {
        self.commands.lock().unwrap().clone()
    }
}

impl Remote for LocalPod {
    fn wait_ssh(&self, _timeout: Duration) -> Result<()> {
        Ok(())
    }

    fn scp_up(&self, local: &str, remote: &str) -> Result<()> {
        self.commands
            .lock()
            .unwrap()
            .push(format!("scp {local} {remote}"));
        std::fs::copy(local, self.sandboxed(remote))?;
        Ok(())
    }

    fn ssh_until(&self, cmd: &str, deadline: Instant) -> Result<ssh::Run, ssh::DeadlineError> {
        self.commands.lock().unwrap().push(cmd.to_string());
        if cmd.contains(crate::shell::POD_DEADLINE_PATH) {
            use std::sync::atomic::Ordering::SeqCst;
            let armed = self
                .ttl_arms
                .try_update(SeqCst, SeqCst, |left| left.checked_sub(1))
                .is_ok();
            return Ok(ssh::Run {
                code: if armed { 0 } else { 255 },
                stdout: String::new(),
                stderr: String::new(),
            });
        }
        let path = format!(
            "{}:{}",
            self.dir.join("bin").display(),
            std::env::var("PATH").unwrap_or_default()
        );
        let mut c = std::process::Command::new("sh");
        c.arg("-c").arg(self.sandboxed(cmd)).env("PATH", path);
        let out = ssh::output_until(&mut c, deadline)?;
        Ok(ssh::Run {
            code: out.status.code().unwrap_or(-1),
            stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
            stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        })
    }
}

fn fake_exec_pod() -> ExecPod {
    ExecPod {
        pod_id: "pod-1".into(),
        host: String::new(),
        port: 0,
        image_digest: DIGEST.into(),
    }
}

/// A tracked exec run on `pod-1`, in a fresh in-memory state DB and a cloud that holds the pod.
fn exec_on_fake_pod(a: &ExecArgs, remote: &LocalPod) -> (Result<()>, Db, FakePods) {
    let db = Db::open(":memory:").unwrap();
    db.create_run(&exec_run("exec-1")).unwrap();
    db.set_pod("exec-1", "pod-1", None, None).unwrap();
    let cloud = FakePods::default();
    cloud.seed("pod-1", "poot-orch-x-exec-1-a1", true);
    let logpath = unique_temp_dir("log").join("exec-1.log");
    let end = exec_on_pod(&db, &cloud, remote, a, "exec-1", &logpath, &fake_exec_pod());
    (end.result, db, cloud)
}

/// SC-002: a remote command past `--max-cmd` is killed at the deadline with the typed timeout, and
/// the failed exec still tears the pod down. Giving the command a longer deadline than `--max-cmd`
/// lets `sleep 20` finish and this goes red.
#[test]
fn exec_kills_a_command_that_outlives_max_cmd() {
    let pod = LocalPod::new(0);
    let a = exec_args_with(&["--cmd", "sleep 20", "--max-cmd", "2s"]);
    #[expect(
        clippy::disallowed_methods,
        reason = "legacy real-child timeout test measures wall-clock elapsed time"
    )]
    let started = Instant::now();
    let (result, db, cloud) = exec_on_fake_pod(&a, &pod);
    let elapsed = started.elapsed();

    let err = result.unwrap_err();
    assert_eq!(
        err.downcast_ref::<ssh::DeadlineError>(),
        Some(&ssh::DeadlineError::Timeout),
        "{err:#}"
    );
    assert!(
        elapsed >= Duration::from_secs(2) && elapsed < Duration::from_secs(10),
        "killed at --max-cmd, elapsed {elapsed:?}"
    );
    assert!(cloud.ids().is_empty(), "the pod was torn down");
    assert_eq!(db.run_status("exec-1").unwrap().as_deref(), Some("failed"));
}

/// The pod-side deadline write (`/run/poot/deadline`) is the first remote command, and it is the default
/// window: `--max-cmd` plus `--keep-warm` plus the margin. Not writing it leaves a dead orchestrator's pod
/// billing past the boot deadline.
#[test]
fn exec_arms_the_pod_ttl_before_anything_else() {
    let pod = LocalPod::new(0);
    let a = exec_args_with(&["--cmd", "true", "--max-cmd", "10m", "--keep-warm", "20"]);
    let before = now_secs();
    let (result, _db, _cloud) = exec_on_fake_pod(&a, &pod);
    let after = now_secs();
    result.unwrap();
    let commands = pod.commands();
    let first = commands.first().expect("first remote command");
    let expected_secs = (10 + 20 + 30) * 60;
    let written = parse_written_deadline(first).expect("first command writes /run/poot/deadline");
    assert!(
        (before + expected_secs..=after + expected_secs).contains(&written),
        "written={written}, expected in [{}, {}] ({first})",
        before + expected_secs,
        after + expected_secs
    );
    assert_eq!(
        *first,
        crate::shell::write_deadline_command(Timestamp::from_secs(written))
    );
    assert_eq!(
        pod_ttl(&exec_args_with(&["--cmd", "x", "--pod-ttl", "5"])).as_secs(),
        300
    );
}

/// Extract the unix timestamp written by [`crate::shell::write_deadline_command`].
pub(super) fn parse_written_deadline(cmd: &str) -> Option<i64> {
    let rest = cmd.split("printf '%s\\n' '").nth(1)?;
    let num = rest.split('\'').next()?;
    num.parse::<i64>().ok()
}

/// An exec's setup and command see the digest of the image the pod runs in `POOT_BENCH_IMAGE_DIGEST`, so a
/// result they record names its image. Both commands fail unless the variable holds the digest. Mutation:
/// `ExecEnvironment::command` returns `cmd` unchanged and this goes red (`command exited non-zero`).
#[test]
fn an_exec_passes_the_image_digest_to_its_setup_and_command() {
    let check = format!("test \"$POOT_BENCH_IMAGE_DIGEST\" = {DIGEST}");
    let a = exec_args_with(&["--setup", &check, "--cmd", &check]);

    let (result, _db, _cloud) = exec_on_fake_pod(&a, &LocalPod::new(0));

    result.unwrap();
}

/// A kept-warm pod does not carry one exec's kernels into the next (POOT-1692 F3). Two execs run on one pod, as the
/// second adopts the first's pod. The first sees a kernel cache directory that exists and is empty, fills it, and
/// leaves its path on the pod; the second sees another directory, which is empty too, so a build of poot that runs
/// there reads no kernel another build compiled. Setup and command of one exec share their directory.
/// Mutation: give every exec one fixed `POOT_KERNEL_CACHE_DIR` in `ExecEnvironment::command`; the second exec's
/// directory holds the first's kernel and this goes red (`command exited non-zero`).
#[test]
fn every_exec_on_a_kept_warm_pod_gets_a_kernel_cache_of_its_own() {
    let pod = LocalPod::new(0);
    let empty =
        r#"test -d "$POOT_KERNEL_CACHE_DIR" && test -z "$(ls -A "$POOT_KERNEL_CACHE_DIR")""#;
    let first = exec_args_with(&[
        "--setup",
        &format!(r#"{empty} && echo "$POOT_KERNEL_CACHE_DIR" > /root/setup-cache"#),
        "--cmd",
        r#"test "$POOT_KERNEL_CACHE_DIR" = "$(cat /root/setup-cache)" \
           && echo "a kernel" > "$POOT_KERNEL_CACHE_DIR/k0.ptx" \
           && echo "$POOT_KERNEL_CACHE_DIR" > /root/first-cache"#,
    ]);
    let (result, _db, _cloud) = exec_on_fake_pod(&first, &pod);
    result.unwrap();
    let first_cache = std::fs::read_to_string(pod.dir.join("first-cache")).unwrap();
    assert!(
        std::path::Path::new(first_cache.trim())
            .join("k0.ptx")
            .is_file(),
        "the first exec's kernel is in the directory it was given: {first_cache}"
    );

    let second = exec_args_with(&[
        "--cmd",
        &format!(r#"{empty} && test "$POOT_KERNEL_CACHE_DIR" != "$(cat /root/first-cache)""#),
    ]);
    let (result, _db, _cloud) = exec_on_fake_pod(&second, &pod);
    result.unwrap();
}

/// Across consecutive `exec`s on a kept-warm pod, `exec.*` directories older than the pod's last `exec` are
/// removed so per-exec kernel caches never accumulate beyond the previous and current `exec` (POOT-1705).
///
/// Mutations, each red: never remove prior `exec.*` directories (3+ directories accumulate); remove every prior
/// `exec.*` directory without sparing `last` (the previous exec's directory disappears on the second exec).
#[test]
fn per_exec_kernel_caches_older_than_the_last_exec_are_removed() {
    let pod = LocalPod::new(0);
    let list_exec_dirs = || {
        let mut dirs: Vec<PathBuf> = std::fs::read_dir(pod.dir.join(".poot-kernel-caches"))
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("exec."))
            })
            .collect();
        dirs.sort();
        dirs
    };
    let run_exec_n = |n: usize| -> PathBuf {
        let out = format!("/root/cache-{n}");
        let cmd = format!(
            r#"test -d "$POOT_KERNEL_CACHE_DIR" \
               && test -z "$(ls -A "$POOT_KERNEL_CACHE_DIR")" \
               && echo "kernel-{n}" > "$POOT_KERNEL_CACHE_DIR/k{n}.ptx" \
               && printf '%s' "$POOT_KERNEL_CACHE_DIR" > {out}"#
        );
        let args = exec_args_with(&["--cmd", &cmd]);
        let (result, _db, _cloud) = exec_on_fake_pod(&args, &pod);
        result.unwrap();
        PathBuf::from(
            std::fs::read_to_string(pod.dir.join(format!("cache-{n}")))
                .unwrap()
                .trim(),
        )
    };

    let dir1 = run_exec_n(1);
    assert_eq!(list_exec_dirs(), vec![dir1.clone()]);

    let dir2 = run_exec_n(2);
    assert_ne!(dir1, dir2);
    assert!(
        dir1.join("k1.ptx").is_file() && dir2.join("k2.ptx").is_file(),
        "the pod's last exec directory ({dir1:?}) stays alongside the current one ({dir2:?})"
    );
    assert_eq!(list_exec_dirs().len(), 2);

    let dir3 = run_exec_n(3);
    assert_ne!(dir2, dir3);
    assert!(
        !dir1.exists(),
        "per-exec directory older than the pod's last exec must be removed: {dir1:?}"
    );
    assert!(
        dir2.join("k2.ptx").is_file() && dir3.join("k3.ptx").is_file(),
        "the pod's last exec ({dir2:?}) and current exec ({dir3:?}) stay"
    );
    assert_eq!(list_exec_dirs().len(), 2);

    let dir4 = run_exec_n(4);
    assert!(!dir1.exists() && !dir2.exists());
    assert!(dir3.join("k3.ptx").is_file() && dir4.join("k4.ptx").is_file());
    assert_eq!(list_exec_dirs().len(), 2);
}

/// SC-005: a patch step that fails fails the exec, and the command never runs. Chaining the steps
/// with `;` lets the trailing `chmod` succeed and this goes red. The control shows the same exec
/// running its command once the patch succeeds.
#[test]
fn a_failing_remote_patch_step_fails_the_exec() {
    let bin = unique_temp_dir("bin").join("runner");
    std::fs::write(&bin, "not an elf").unwrap();
    let bin = bin.to_str().unwrap();

    let broken = LocalPod::new(3);
    let a = exec_args_with(&["--cmd", "echo ran", "--bin", bin]);
    let (result, _db, _cloud) = exec_on_fake_pod(&a, &broken);
    let err = format!("{:#}", result.unwrap_err());
    assert!(err.contains("binary patch failed (rc=3)"), "{err}");
    assert!(
        !broken.commands().iter().any(|c| c.ends_with("echo ran")),
        "the command must not run on an unpatched binary: {:?}",
        broken.commands()
    );

    let sound = LocalPod::new(0);
    let (result, _db, _cloud) = exec_on_fake_pod(&a, &sound);
    result.unwrap();
    assert!(sound.commands().iter().any(|c| c.ends_with("echo ran")));
}

/// A pod and a DB shared with the signal handler thread.
#[derive(Clone, Default)]
struct SharedPods {
    deleted: std::sync::Arc<std::sync::Mutex<Vec<String>>>,
}

impl PodApi for SharedPods {
    fn get_pod(&self, _id: &str) -> Result<Pod> {
        unimplemented!("not used")
    }
    fn list_pods(&self) -> Result<Vec<Pod>> {
        unimplemented!("not used")
    }
    fn gpu_catalog(&self) -> Result<GpuCatalog> {
        unimplemented!("not used")
    }
    fn delete_pod(&self, id: &str) -> Result<()> {
        self.deleted.lock().unwrap().push(id.to_string());
        Ok(())
    }
}

impl PodCreate for SharedPods {
    fn create_pod(&self, _spec: &CreateSpec<'_>) -> Result<Pod> {
        unimplemented!("the pod already exists")
    }
    fn tick(&self) -> Result<()> {
        Ok(())
    }
    fn intent_outcome(&self, _intent: i64) -> Result<IntentOutcome> {
        unimplemented!("the fake makes no create intents")
    }
    fn claim_admission(&self) -> ClaimAdmission<'_> {
        unimplemented!("no pod is taken over")
    }
}

/// SC-001: a SIGTERM delivered while `exec` is mid-command runs the teardown once: the pod is
/// deleted and the run row is terminal. Without the installed handler the signal kills this process.
#[test]
fn sigterm_during_an_exec_tears_the_pod_down_once() {
    let state_db = unique_temp_dir("sig").join("state.db");
    let state_db = state_db.to_str().unwrap().to_string();
    {
        let db = Db::open(&state_db).unwrap();
        db.create_run(&exec_run("exec-1")).unwrap();
        db.set_pod("exec-1", "pod-1", None, None).unwrap();
    }
    let pods = SharedPods::default();
    let pod = std::sync::Arc::new(LocalPod::new(0));

    let (done_tx, done_rx) = std::sync::mpsc::channel();
    install_signal_teardown(
        {
            let (state_db, pods) = (state_db.clone(), pods.clone());
            move || {
                let db = Db::open(&state_db).unwrap();
                exec_signal_teardown(&db, &pods, "exec-1", false).unwrap();
            }
        },
        move || done_tx.send(()).unwrap(),
    )
    .unwrap();

    let exec = {
        let (state_db, pods, pod) = (state_db.clone(), pods.clone(), pod.clone());
        std::thread::spawn(move || {
            let db = Db::open(&state_db).unwrap();
            let a = exec_args_with(&["--cmd", "sleep 20", "--max-cmd", "60s"]);
            let logpath = unique_temp_dir("log").join("exec-1.log");
            let _ = exec_on_pod(&db, &pods, &*pod, &a, "exec-1", &logpath, &fake_exec_pod());
        })
    };
    #[expect(
        clippy::disallowed_methods,
        reason = "legacy signal test polls child command thread with wall-clock deadline"
    )]
    let started = Instant::now();
    #[expect(
        clippy::disallowed_methods,
        reason = "legacy signal test polls child command thread"
    )]
    while !pod.commands().iter().any(|c| c.ends_with("sleep 20")) {
        assert!(
            started.elapsed() < Duration::from_secs(10),
            "exec never reached its command"
        );
        std::thread::sleep(Duration::from_millis(20));
    }

    let status = std::process::Command::new("kill")
        .args(["-TERM", &std::process::id().to_string()])
        .status()
        .unwrap();
    assert!(status.success());
    done_rx
        .recv_timeout(Duration::from_secs(10))
        .expect("the SIGTERM handler ran its teardown");

    assert_eq!(
        *pods.deleted.lock().unwrap(),
        ["pod-1"],
        "terminated exactly once"
    );
    let db = Db::open(&state_db).unwrap();
    assert_eq!(db.run_status("exec-1").unwrap().as_deref(), Some("aborted"));
    drop(exec); // still inside `sleep 20`; the process exit ends it
}

/// `--keep` leaves the pod to the next `reap` but still marks the signalled run terminal.
#[test]
fn signal_teardown_with_keep_leaves_the_pod_and_ends_the_run() {
    let db = Db::open(":memory:").unwrap();
    db.create_run(&exec_run("exec-1")).unwrap();
    db.set_pod("exec-1", "pod-1", None, None).unwrap();
    let pods = SharedPods::default();
    exec_signal_teardown(&db, &pods, "exec-1", true).unwrap();
    assert!(pods.deleted.lock().unwrap().is_empty());
    assert_eq!(db.run_status("exec-1").unwrap().as_deref(), Some("aborted"));
}

/// A stand-in `cargo` that insists on `--release --message-format=json` and prints `messages`.
fn fake_cargo(dir: &Path, messages: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let script = dir.join("fake-cargo");
    std::fs::write(
            &script,
            format!(
                "#!/bin/sh\n\
                 case \"$*\" in *--release*--message-format=json*) ;; *) echo \"bad args: $*\" >&2; exit 2;; esac\n\
                 cat <<'JSON'\n{messages}\nJSON\n"
            ),
        )
        .unwrap();
    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
    script
}

fn artifact_message(manifest: &Path, executable: &Path) -> String {
    serde_json::json!({
        "reason": "compiler-artifact",
        "manifest_path": manifest,
        "target": {"name": RUNNER_BIN, "kind": ["bin"]},
        "executable": executable,
        "fresh": false,
    })
    .to_string()
}

/// SC-003: a stale runner sits at `runner_dir/target/release/poot-bench-runner` while cargo reports
/// the binary it built elsewhere (an exported CARGO_TARGET_DIR). The build returns cargo's path.
/// The fixed-path lookup returns the stale binary.
#[test]
fn runner_binary_is_the_artifact_cargo_reports_not_the_stale_target_dir_one() {
    let dir = unique_temp_dir("runner-artifact");
    let runner_dir = dir.join("runner");
    let stale = runner_dir.join("target/release").join(RUNNER_BIN);
    std::fs::create_dir_all(stale.parent().unwrap()).unwrap();
    std::fs::write(runner_dir.join("Cargo.toml"), "").unwrap();
    std::fs::write(&stale, "stale").unwrap();
    let built = dir.join("shared-target").join(RUNNER_BIN);
    std::fs::create_dir_all(built.parent().unwrap()).unwrap();
    std::fs::write(&built, "fresh").unwrap();
    let cargo = fake_cargo(
        &dir,
        &artifact_message(&runner_dir.join("Cargo.toml"), &built),
    );

    let uploaded = build_runner_artifact(cargo.to_str().unwrap(), &runner_dir).unwrap();
    assert_eq!(uploaded, built);
    assert_eq!(std::fs::read_to_string(&uploaded).unwrap(), "fresh");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// SC-003, refusal: cargo reports no runner executable (or one for a different package) while a
/// stale binary sits at the old fixed path. The build refuses; nothing is uploaded.
#[test]
fn runner_build_refuses_when_cargo_reports_no_artifact_for_this_package() {
    let dir = unique_temp_dir("runner-refuse");
    let runner_dir = dir.join("runner");
    let stale = runner_dir.join("target/release").join(RUNNER_BIN);
    std::fs::create_dir_all(stale.parent().unwrap()).unwrap();
    std::fs::write(runner_dir.join("Cargo.toml"), "").unwrap();
    std::fs::write(&stale, "stale").unwrap();
    let other_package = dir.join("other");
    std::fs::create_dir_all(&other_package).unwrap();
    std::fs::write(other_package.join("Cargo.toml"), "").unwrap();
    let other_bin = other_package.join(RUNNER_BIN);
    std::fs::write(&other_bin, "someone else's").unwrap();

    for (case, messages) in [
        (
            "no artifact",
            r#"{"reason":"build-finished","success":true}"#.to_string(),
        ),
        (
            "another package's runner",
            artifact_message(&other_package.join("Cargo.toml"), &other_bin),
        ),
    ] {
        let cargo = fake_cargo(&dir, &messages);
        let err = build_runner_artifact(cargo.to_str().unwrap(), &runner_dir).unwrap_err();
        assert!(
            format!("{err:#}").contains("refusing to upload"),
            "{case}: {err:#}"
        );
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// SC-001: `run` pins its image tag to a digest before any run row or pod exists; the run records the digest
/// reference, the pods are created from it, and the sweep command exports its digest, so the `env.json` the
/// sweep writes names the image that ran. Mutation: `pin_run_image` returns `a` unpinned, or `sweep_command`
/// drops `POOT_BENCH_IMAGE_DIGEST`, and this goes red. `sweep` refuses a run whose image is still a tag.
#[test]
fn a_run_records_the_digest_of_the_image_it_ran() {
    let registry = MockRegistry::resolving_to(DIGEST);
    let args = pin_run_image(&registry, run_args(&[])).unwrap();
    let by_digest = format!("ghcr.io/kikijiki/poot-bench@{DIGEST}");
    assert_eq!(args.image, by_digest);
    assert_eq!(
        registry.asked.borrow().as_slice(),
        ["ghcr.io/kikijiki/poot-bench:latest"]
    );

    let run = requested_run(&args, &[], "abc", "run-1".into());
    assert_eq!(run.image, by_digest);

    let cmd = sweep_command(
        pinned_digest(&run.image).unwrap(),
        "/root/models",
        "qwen3-0.6b",
        "run-1-qwen3-0.6b",
        "decode-curve",
        1,
        &[],
    );
    assert!(
        cmd.contains(&format!("POOT_BENCH_IMAGE_DIGEST={DIGEST} ")),
        "{cmd}"
    );
}

/// A tag the registry refuses to resolve ends the run before it starts, and a run whose image is a tag
/// names no digest to record.
#[test]
fn a_run_whose_image_cannot_be_pinned_does_not_start() {
    let Err(err) = pin_run_image(&MockRegistry::refusing(), run_args(&[])) else {
        panic!("a refused tag must not pin");
    };
    assert!(format!("{err:#}").contains("denied"), "{err:#}");

    let err = pinned_digest("ghcr.io/kikijiki/poot-bench:latest").unwrap_err();
    assert!(err.to_string().contains("not pinned"), "{err}");
}

/// SC-001: the sweep command names the model, scenario and repeats, and exports neither provenance variable:
/// the row's `build_sha` (embedded in the runner at build time) is the one provenance.
#[test]
fn the_sweep_command_passes_the_cell_and_repeats_and_exports_no_provenance() {
    let cmd = sweep_command(
        DIGEST,
        "/root/models",
        "qwen3-0.6b",
        "run-1-qwen3-0.6b",
        "decode-curve",
        5,
        &[],
    );

    assert!(cmd.contains("MODELS_DIR=/root/models "), "{cmd}");
    assert!(cmd.contains("--model qwen3-0.6b "), "{cmd}");
    assert!(cmd.contains("--scenario decode-curve "), "{cmd}");
    assert!(cmd.contains("--run-id run-1-qwen3-0.6b "), "{cmd}");
    assert!(cmd.contains("--repeats 5 "), "{cmd}");
    for provenance in ["POOT_GIT_SHA", "POOT_TARGET"] {
        assert!(!cmd.contains(provenance), "{provenance} in {cmd}");
    }
}

/// A new run records the repeats it was asked for.
#[test]
fn a_new_run_records_the_repeats_it_was_asked_for() {
    let db = Db::open(":memory:").unwrap();
    let Command::Run(args) = Cli::try_parse_from([
        "poot-orchestrator",
        "run",
        "--budget-usd",
        "5",
        "--repeats",
        "5",
    ])
    .unwrap()
    .command
    else {
        panic!("`run` parses to Command::Run");
    };

    let (run, _) =
        resolve_run(&db, &FakePods::default(), &args, &[], "abc", Duration::ZERO).unwrap();

    assert_eq!(run.repeats, 5);
}

#[test]
fn repeats_default_to_one_and_must_be_positive() {
    let Command::Run(args) = Cli::try_parse_from(["poot-orchestrator", "run", "--budget-usd", "5"])
        .unwrap()
        .command
    else {
        panic!("`run` parses to Command::Run");
    };
    assert_eq!(args.repeats, 1);
    let Command::Run(args) = Cli::try_parse_from([
        "poot-orchestrator",
        "run",
        "--budget-usd",
        "5",
        "--repeats",
        "5",
    ])
    .unwrap()
    .command
    else {
        panic!("`run` parses to Command::Run");
    };
    assert_eq!(args.repeats, 5);
    assert!(
        Cli::try_parse_from([
            "poot-orchestrator",
            "run",
            "--budget-usd",
            "5",
            "--repeats",
            "0"
        ])
        .is_err()
    );
}
const GGUF_MANIFEST: &str = r#"
[[model]]
id = "big-gguf"
hf_repo = "org/big-GGUF"
local_dir = "big-gguf"
hf_include = ["Q4/*.gguf", "tok.json"]
hf_revision = "0123abc"
weights_file = "Q4/big-00001-of-00004.gguf"
frameworks.poot = { precision = "q4_k" }
frameworks.llamacpp = { support = true, precision = "q4_k_xl" }
[[model]]
id = "fp8"
hf_repo = "org/fp8"
frameworks.poot = { precision = "e4m3block128" }
frameworks.llamacpp = { support = false, reason = "no GGUF" }
[[model]]
id = "dense"
hf_repo = "org/dense"
frameworks.poot = { precision = "bf16" }
frameworks.llamacpp = { support = true, precision = "f16" }
"#;

fn manifest_model(id: &str) -> Model {
    parse_manifest_models(GGUF_MANIFEST)
        .unwrap()
        .into_iter()
        .find(|m| m.id == id)
        .unwrap()
}

/// A model that names `hf_include` downloads those files only; one that names none downloads the repo.
#[test]
fn the_download_fetches_only_the_included_files() {
    let big = download_command(
        &manifest_model("big-gguf"),
        "org/big-GGUF",
        "/root/models/big-gguf",
    );
    assert!(
            big.contains("hf download org/big-GGUF --revision 0123abc --local-dir /root/models/big-gguf --include 'Q4/*.gguf' --include 'tok.json' >"),
            "{big}"
        );
    let dense = download_command(&manifest_model("dense"), "org/dense", "/root/models/dense");
    assert!(!dense.contains("--include"), "{dense}");
    assert!(!dense.contains("--revision"), "{dense}");
}

/// The volume cache probe looks for the file the runners are handed, not a `config.json` a GGUF repo lacks.
#[test]
fn the_cache_probe_looks_for_the_weights_file() {
    assert_eq!(
        cached_probe(&manifest_model("big-gguf"), "/workspace/models/big-gguf"),
        "test -f /workspace/models/big-gguf/Q4/big-00001-of-00004.gguf"
    );
    assert_eq!(
        cached_probe(&manifest_model("dense"), "/workspace/models/dense"),
        "test -f /workspace/models/dense/config.json"
    );
}

/// The f16 pre-conversion runs for a safetensors model llama.cpp runs, and for no other: not for a GGUF
/// download, not for a model the manifest marks llama.cpp-unsupported.
#[test]
fn the_f16_gguf_is_made_only_for_a_llamacpp_model_that_downloads_as_safetensors() {
    let dense = preconvert_command(&manifest_model("dense"), "/root/models/dense").unwrap();
    assert!(dense.contains("convert_hf_to_gguf.py /root/models/dense --outfile /root/models/dense/dense-f16.gguf --outtype f16"), "{dense}");
    assert_eq!(preconvert_command(&manifest_model("big-gguf"), "/d"), None);
    assert_eq!(preconvert_command(&manifest_model("fp8"), "/d"), None);
}

/// There is no CUDA floor unless one is given: the flag has no default, and it takes a version.
#[test]
fn a_run_has_no_cuda_floor_unless_told() {
    let parse = |extra: &[&str]| {
        let mut argv = vec![
            "poot-orchestrator",
            "run",
            "--budget-usd",
            "5",
            "--max-burn-usd-per-hour",
            "5",
        ];
        argv.extend_from_slice(extra);
        let Command::Run(args) = Cli::try_parse_from(argv).unwrap().command else {
            panic!("`run` parses to Command::Run");
        };
        args.min_cuda_version
    };
    assert_eq!(parse(&[]), None);
    assert_eq!(
        parse(&["--min-cuda-version", "13.0"]),
        Some("13.0".parse().unwrap())
    );
    assert!(
        Cli::try_parse_from([
            "poot-orchestrator",
            "run",
            "--budget-usd",
            "5",
            "--min-cuda-version",
            "thirteen"
        ])
        .is_err()
    );
}

fn request(id: &str, status: &str, repeats: u32) -> Run {
    Run {
        models: vec!["qwen3-0.6b".into()],
        repeats,
        ..sweep_run(id, status, None)
    }
}

/// A second `run` of the request a failed run made continues its result set: it is named by the failed run,
/// so the repeats the failed run gathered and the ones this run adds are one `<set>-<model>-rN` set.
/// Mutation: ignore the status filter in `resumable_set_id` and the "done run" case goes red.
#[test]
fn a_rerun_of_a_failed_request_continues_its_result_set() {
    let db = Db::open(":memory:").unwrap();
    db.create_run(&request("run-1000", "failed", 5)).unwrap();
    let again = request("run-9000", "new", 5);
    db.create_run(&again).unwrap();

    let set = db.resumable_set_id(&again, 9_000, 24 * 3600).unwrap();

    assert_eq!(set.as_deref(), Some("run-1000"));
    db.set_set_id(&again.id, "run-1000").unwrap();
    assert_eq!(db.set_id("run-9000").unwrap(), "run-1000");
    assert_eq!(db.set_id("run-1000").unwrap(), "run-1000");
}

/// Only the same request resumes: another repeat count, an older failure, or a finished run does not.
#[test]
fn a_different_or_stale_or_finished_request_is_not_resumed() {
    let db = Db::open(":memory:").unwrap();
    db.create_run(&request("run-99500", "failed", 3)).unwrap();
    db.create_run(&request("run-99600", "done", 5)).unwrap();
    db.create_run(&request("run-100", "failed", 5)).unwrap();
    let again = request("run-100000", "new", 5);
    db.create_run(&again).unwrap();

    // run-99500 asked for 3 repeats, run-99600 finished, run-100 is older than the window.
    assert_eq!(db.resumable_set_id(&again, 100_000, 3600).unwrap(), None);
}

/// The body of a gathered set's file: its `env.json` names the GPU, which is part of the committed name.
fn local_body(file: &str) -> &'static str {
    if file == "env.json" {
        r#"{"gpu_name":"NVIDIA GeForce RTX 3090"}"#
    } else {
        "x"
    }
}

/// Five repeats gathered under their committed names, `--extend-set` and `--repeats 10`: the run takes the
/// first run's set id, finds repeats 1-5 local, and its sweep command runs only 6-10. Mutation: ignore
/// `a.extend_set` in `resolve_run` and the run gets a set id of its own (red on the first assertion).
#[test]
fn extending_the_sets_of_a_finished_run_runs_only_the_new_repeats() {
    let tmp = std::env::temp_dir().join(format!("poot-extend-test-{}", std::process::id()));
    let results = tmp.join("results");
    let set = "run-1792632197-3202502";
    for n in 1..=5 {
        let dir = results.join(format!("2026-10-22-geforce-rtx-3090-dense-012317-r{n}"));
        std::fs::create_dir_all(&dir).unwrap();
        for file in ["env.json", "results.jsonl", "report.md"] {
            std::fs::write(dir.join(file), local_body(file)).unwrap();
        }
    }
    let models = [manifest_model("dense")];
    assert_eq!(extension_set(&results, set, &models).unwrap(), set);
    let err = extension_set(&results, set, &[manifest_model("fp8")]).unwrap_err();
    assert!(
        format!("{err:#}").contains("no gathered set of fp8"),
        "{err:#}"
    );
    assert!(extension_set(&results, "run-1-1", &models).is_err());

    let db = Db::open(":memory:").unwrap();
    let args = run_args(&["--repeats", "10", "--extend-set", set]);
    let (run, _) =
        resolve_run(&db, &FakePods::default(), &args, &[], "abc", Duration::ZERO).unwrap();
    assert_eq!(db.set_id(&run.id).unwrap(), set);

    let dirs = run.model_snapshot_dirs(&format!("{set}-dense"));
    let present = gather::repeats_present(&results, &dirs);
    let cmd = sweep_command(
        DIGEST,
        "/root/models",
        "dense",
        &format!("{set}-dense"),
        "decode-curve",
        10,
        &present,
    );
    assert_eq!(dirs.len(), 10);
    assert_eq!(present, [1, 2, 3, 4, 5]);
    assert!(
            cmd.contains("--run-id run-1792632197-3202502-dense --repeats 10 --skip-repeats 1,2,3,4,5 --skip-unsupported"),
            "{cmd}"
        );
    std::fs::remove_dir_all(&tmp).unwrap();
}

/// The repeats already local are not asked of the new pod: the sweep command skips them, and a model whose
/// repeats are all local runs nothing. Mutation: drop `--skip-repeats` from `sweep_command` and this goes red.
#[test]
fn the_resumed_sweep_skips_the_repeats_already_gathered() {
    let tmp = std::env::temp_dir().join(format!("poot-resume-test-{}", std::process::id()));
    let results = tmp.join("results");
    let dirs: Vec<String> = (1..=5)
        .map(|n| format!("run-1000-qwen3-0.6b-r{n}"))
        .collect();
    // Gathered sets are on disk under their committed names, not the pod's.
    let local = |dir: &String| {
        results.join(gather::canonical_dir(dir, Some("NVIDIA GeForce RTX 3090")).unwrap())
    };
    for dir in &dirs[..3] {
        std::fs::create_dir_all(local(dir)).unwrap();
        for file in ["env.json", "results.jsonl", "report.md"] {
            std::fs::write(local(dir).join(file), local_body(file)).unwrap();
        }
    }
    // r4 is on disk but unfinished (no report.md): it is run again.
    std::fs::create_dir_all(local(&dirs[3])).unwrap();
    std::fs::write(local(&dirs[3]).join("results.jsonl"), "x").unwrap();

    let present = gather::repeats_present(&results, &dirs);
    let cmd = sweep_command(
        DIGEST,
        "/root/models",
        "qwen3-0.6b",
        "run-1000-qwen3-0.6b",
        "decode-curve",
        5,
        &present,
    );

    assert_eq!(present, [1, 2, 3]);
    assert!(
        cmd.contains("--repeats 5 --skip-repeats 1,2,3 --skip-unsupported"),
        "{cmd}"
    );
    std::fs::remove_dir_all(&tmp).unwrap();
}
/// Time that passes only when `sleep` is called, and records every sleep. A runaway loop ends in a panic
/// instead of hanging the suite.
#[derive(Default)]
struct FakeClock {
    now: Cell<Duration>,
    sleeps: RefCell<Vec<Duration>>,
}

impl Clock for FakeClock {
    fn now(&self) -> crate::clock::Timestamp {
        crate::clock::Timestamp::from_secs(self.now.get().as_secs() as i64)
    }
    fn monotonic(&self) -> crate::clock::Tick {
        crate::clock::Tick::from_millis(
            u64::try_from(self.now.get().as_millis()).unwrap_or(u64::MAX),
        )
    }
    fn sleep_until(&self, target: crate::clock::Tick) {
        let d = target.saturating_duration_since(self.monotonic());
        assert!(self.sleeps.borrow().len() < 500, "runaway retry loop");
        self.sleeps.borrow_mut().push(d);
        self.now.set(self.now.get() + d);
    }
}

fn two_gpu_cfg<'a>(owner: &'a PodOwnerPrefix) -> ProvisionCfg<'a> {
    ProvisionCfg {
        gpu_types: "NVIDIA H100 80GB HBM3,NVIDIA H200",
        ..provision_cfg(owner, "run-1")
    }
}

/// Capacity refused for four full passes, then granted: exactly one pod is created, and the waits between
/// passes grow 20, 30, 45, 68 s (each with up to a tenth of jitter on top). Mutations: no sleep (empty
/// list), a fixed interval (not growing), a hard cap on passes (the fifth pass never comes) each go red.
#[test]
fn capacity_refused_for_several_passes_is_waited_out_with_growing_pauses() {
    let owner = Db::open(":memory:").unwrap().pod_owner_prefix().unwrap();
    let cloud = FakePods::default();
    cloud.refuse_creates.set(8);
    let clock = FakeClock::default();
    let waiting = RefCell::new(Vec::new());

    provision_pod(
        &cloud,
        &two_gpu_cfg(&owner),
        &HashMap::new(),
        |pass| waiting.borrow_mut().push(pass),
        &clock,
    )
    .unwrap();

    assert_eq!(cloud.ids().len(), 1, "exactly one pod");
    let sleeps: Vec<u64> = clock.sleeps.borrow().iter().map(|d| d.as_secs()).collect();
    assert_eq!(sleeps.len(), 4, "{sleeps:?}");
    for (got, base) in sleeps.iter().zip([20u64, 30, 45, 68]) {
        assert!(*got >= base && *got <= base + base / 10 + 1, "{sleeps:?}");
    }
    assert_eq!(*waiting.borrow(), [1, 2, 3, 4]);
}

#[test]
fn the_backoff_grows_by_half_each_pass_and_stops_at_five_minutes() {
    let got: Vec<u64> = (1..=10).map(capacity_backoff_secs).collect();
    assert_eq!(got, [20, 30, 45, 68, 101, 152, 228, 300, 300, 300]);
}

/// A refusal waiting cannot fix (a 4xx that is not about capacity) fails at once with its message, after one
/// try per cloud and no waiting. Mutation: treat every create error as capacity and the clock panics as runaway.
#[test]
fn a_non_capacity_refusal_fails_at_once() {
    let owner = Db::open(":memory:").unwrap().pod_owner_prefix().unwrap();
    let cloud = FakePods::default();
    *cloud.refuse_with.borrow_mut() = Some((422, "Unknown GPU type: x".into()));
    let clock = FakeClock::default();

    let err = provision_pod(
        &cloud,
        &two_gpu_cfg(&owner),
        &HashMap::new(),
        |_| {},
        &clock,
    )
    .unwrap_err();

    assert!(err.downcast_ref::<Unrecoverable>().is_some(), "{err:#}");
    assert!(format!("{err:#}").contains("Unknown GPU type"), "{err:#}");
    assert_eq!(cloud.creates.get(), 1);
    assert!(clock.sleeps.borrow().is_empty());
}

/// A 400 saying an image or template is "not available" is a permanent refusal, not a capacity one: it fails at
/// once. Mutation: restore the broad "not available" text match in `CreateError::is_capacity` and the clock
/// panics as runaway.
#[test]
fn a_400_saying_the_image_is_not_available_fails_at_once() {
    let owner = Db::open(":memory:").unwrap().pod_owner_prefix().unwrap();
    let cloud = FakePods::default();
    *cloud.refuse_with.borrow_mut() =
        Some((400, "image poot-bench:missing is not available".into()));
    let clock = FakeClock::default();

    let err = provision_pod(
        &cloud,
        &provision_cfg(&owner, "run-1"),
        &HashMap::new(),
        |_| {},
        &clock,
    )
    .unwrap_err();

    assert!(err.downcast_ref::<Unrecoverable>().is_some(), "{err:#}");
    assert!(format!("{err:#}").contains("not available"), "{err:#}");
    assert_eq!(cloud.creates.get(), 1);
    assert!(clock.sleeps.borrow().is_empty());
}

/// `--cloud all`: one cloud refusing for good while the other only lacks capacity keeps waiting, then rents,
/// whichever cloud is which. Mutation: let the last cloud's answer decide (`refused_for_good = !is_capacity_error(&e)`)
/// and the COMMUNITY-refuses case goes red; let any refusal decide and both do.
#[test]
fn one_cloud_refusing_for_good_does_not_end_the_wait_while_the_other_lacks_capacity() {
    for refusing in [CloudType::Secure, CloudType::Community] {
        let owner = Db::open(":memory:").unwrap().pod_owner_prefix().unwrap();
        let cloud = FakePods::default();
        let refusal = Some((400, "unknown GPU type".to_string()));
        match refusing {
            CloudType::Secure => *cloud.refuse_secure_with.borrow_mut() = refusal,
            CloudType::Community => *cloud.refuse_community_with.borrow_mut() = refusal,
        }
        // The other cloud has no capacity once, then accepts.
        cloud.refuse_creates.set(1);
        let cfg = ProvisionCfg {
            cloud: CloudChoice::All,
            ..provision_cfg(&owner, "run-1")
        };
        let clock = FakeClock::default();

        provision_pod(&cloud, &cfg, &HashMap::new(), |_| {}, &clock)
            .unwrap_or_else(|e| panic!("{refusing}: {e:#}"));

        assert_eq!(clock.sleeps.borrow().len(), 1, "{refusing}");
        assert_eq!(cloud.ids().len(), 1, "{refusing}");
    }
}

/// `--cloud all` with every cloud refusing for good fails at once as Unrecoverable.
#[test]
fn every_cloud_refusing_for_good_is_unrecoverable() {
    let owner = Db::open(":memory:").unwrap().pod_owner_prefix().unwrap();
    let cloud = FakePods::default();
    *cloud.refuse_with.borrow_mut() = Some((400, "unknown GPU type".into()));
    let cfg = ProvisionCfg {
        cloud: CloudChoice::All,
        ..provision_cfg(&owner, "run-1")
    };

    let err =
        provision_pod(&cloud, &cfg, &HashMap::new(), |_| {}, &FakeClock::default()).unwrap_err();

    assert!(err.downcast_ref::<Unrecoverable>().is_some(), "{err:#}");
    assert_eq!(cloud.creates.get(), 2);
}

/// `give_up_after` bounds the wait: the run is cancelled with a message listing the GPU types it tried.
#[test]
fn giving_up_names_the_gpu_types_tried() {
    let owner = Db::open(":memory:").unwrap().pod_owner_prefix().unwrap();
    let cloud = FakePods::default();
    cloud.refuse_creates.set(u32::MAX);
    let clock = FakeClock::default();
    let cfg = ProvisionCfg {
        give_up_after: Some(Duration::from_secs(5 * 60)),
        ..two_gpu_cfg(&owner)
    };

    let err = provision_pod(&cloud, &cfg, &HashMap::new(), |_| {}, &clock).unwrap_err();

    let cancelled = err.downcast_ref::<Cancelled>().expect("cancelled");
    assert!(
        cancelled.0.contains("NVIDIA H100 80GB HBM3, NVIDIA H200"),
        "{}",
        cancelled.0
    );
    assert!(clock.now.get() >= Duration::from_secs(5 * 60));
    assert!(cloud.ids().is_empty());
}

/// One `run`'s pod vanishes after repeat 2 of 5: a second pod is provisioned and runs repeats 3-5 only, the
/// run record is one and never 'failed'. Mutation: `repeats_present` returning nothing re-runs 1-5 on pod two.
#[test]
fn a_pod_lost_after_repeat_two_is_replaced_and_only_the_rest_runs() {
    struct Sim<'a> {
        db: &'a Db,
        cloud: &'a FakePods,
        run: Run,
        results: PathBuf,
        owner: PodOwnerPrefix,
        pod: Option<String>,
        ran: Vec<Vec<u32>>,
        statuses: Vec<String>,
    }
    impl Healing for Sim<'_> {
        fn attempt(&mut self, fresh: bool) -> Result<()> {
            if fresh {
                self.pod = None;
            }
            if self.pod.is_none() {
                let cfg = ProvisionCfg {
                    run_id: "run-1",
                    ..provision_cfg(&self.owner, "run-1")
                };
                let pod = provision_pod(
                    &Recorded {
                        pods: self.cloud,
                        db: self.db,
                    },
                    &cfg,
                    &HashMap::new(),
                    |_| {},
                    &FakeClock::default(),
                )?;
                self.pod = Some(pod.pod_id);
            }
            self.statuses
                .push(self.db.run_status("run-1")?.unwrap_or_default());
            let dirs = self.run.model_snapshot_dirs("run-1-m");
            let present = gather::repeats_present(&self.results, &dirs);
            let todo: Vec<u32> = (1..=5).filter(|n| !present.contains(n)).collect();
            self.ran.push(todo.clone());
            for n in todo {
                heal::record_failed_cell(
                    &self.results,
                    &dirs[n as usize - 1],
                    "m",
                    "decode-curve",
                    "stand-in",
                )?;
                if n == 2 && self.ran.len() == 1 {
                    // The pod disappears from RunPod right after repeat 2 is gathered.
                    self.cloud.cloud.borrow_mut().clear();
                    return Err(PodLost {
                        pod_id: self.pod.clone().unwrap(),
                        reason: "gone",
                    }
                    .into());
                }
            }
            Ok(())
        }
        fn pod_reachable(&mut self) -> bool {
            false
        }
        fn reset_setup(&mut self, _: Option<&str>) -> Result<()> {
            Ok(())
        }
        fn discard_pod(&mut self, _: Replacement) {
            let _ = self.db.clear_run_pod("run-1");
        }
        fn skip_cell(&mut self, _: Option<&str>, _: &str, _: &str) -> Result<()> {
            Ok(())
        }
        fn pause(&mut self, _: Duration) {}
    }

    let db = Db::open(":memory:").unwrap();
    let args = run_args(&["--repeats", "5"]);
    let run = Run {
        repeats: 5,
        ..requested_run(&args, &named_models(&["m"]), "abc", "run-1".into())
    };
    db.create_run_with_owner(&run, Some(&live_owner())).unwrap();
    let cloud = FakePods::default();
    cloud.secure_cost.set(Some(0.5));
    let (scratch, results) = scratch_results("heal-results");
    let mut sim = Sim {
        db: &db,
        cloud: &cloud,
        owner: db.pod_owner_prefix().unwrap(),
        run,
        results: results.clone(),
        pod: None,
        ran: Vec::new(),
        statuses: Vec::new(),
    };

    let outcome = heal::supervise(&mut sim, &Cursor::default(), None).unwrap();

    assert_eq!(outcome, Outcome::Done);
    assert_eq!(sim.ran, [vec![1, 2, 3, 4, 5], vec![3, 4, 5]]);
    assert_eq!(cloud.created.get(), 2, "a second pod, once");
    assert_eq!(db.recent_runs(10).unwrap().len(), 1, "one run record");
    assert!(
        sim.statuses.iter().all(|s| s != "failed"),
        "{:?}",
        sim.statuses
    );
    std::fs::remove_dir_all(&scratch).unwrap();
}

/// `--reuse-pod` attaches the run to the named live pod and creates none. Mutation: ignore `a.reuse_pod`
/// (provision anyway) and the pod count is one.
#[test]
fn a_reused_pod_is_not_reprovisioned() {
    let db = Db::open(":memory:").unwrap();
    db.create_pod_record("pod-warm", "H100", "SECURE", None, &run_args(&[]).image)
        .unwrap();
    db.set_pod_endpoint("pod-warm", "1.2.3.4", 40022).unwrap();
    let cloud = FakePods::default();
    cloud.seed("pod-warm", "poot-orch-x-old-a1", true);
    let args = run_args(&["--reuse-pod", "pod-warm"]);

    let (run, endpoint) = resolve_run(
        &db,
        &cloud,
        &args,
        &named_models(&["m"]),
        "abc",
        Duration::ZERO,
    )
    .unwrap();

    assert_eq!(cloud.created.get(), 0);
    assert_eq!(run.pod_id.as_deref(), Some("pod-warm"));
    assert!(endpoint.is_some());
    let missing = run_args(&["--reuse-pod", "pod-nope"]);
    let err = resolve_run(
        &Db::open(":memory:").unwrap(),
        &cloud,
        &missing,
        &named_models(&["m"]),
        "abc",
        Duration::ZERO,
    )
    .unwrap_err();
    assert!(err.downcast_ref::<Unrecoverable>().is_some(), "{err:#}");
}
/// The opening `reap` of a `run` spares a pod an earlier `--keep-pod` run released to idle, so `--reuse-pod`
/// finds it alive; a pod no record covers is still taken. Mutation: drop the `idle` rows from
/// `reap_protection` and the reap deletes the kept pod ("pod-kept") before the run can use it.
#[test]
fn the_opening_reap_spares_the_idle_pod_a_reuse_names() {
    let db = Db::open(":memory:").unwrap();
    let owner = db.pod_owner_prefix().unwrap();
    let image = run_args(&[]).image;
    db.create_pod_record("pod-kept", "H100", "SECURE", None, &image)
        .unwrap();
    db.set_pod_endpoint("pod-kept", "1.2.3.4", 40022).unwrap();
    db.release_pod("pod-kept").unwrap();
    let cloud = FakePods::default();
    cloud.seed("pod-kept", &owner.intent_name(1), true);
    cloud.seed("pod-orphan", &owner.intent_name(2), true);

    let reaped = reap(&db, &cloud, false).unwrap();

    assert_eq!(
        *cloud.deleted.borrow(),
        ["pod-orphan"],
        "reap deleted the pod --keep-pod released ({reaped} reaped)"
    );
    let (run, endpoint) = resolve_run(
        &db,
        &cloud,
        &run_args(&["--reuse-pod", "pod-kept"]),
        &named_models(&["m"]),
        "abc",
        Duration::ZERO,
    )
    .unwrap();
    assert_eq!(run.pod_id.as_deref(), Some("pod-kept"));
    assert!(endpoint.is_some());
    assert_eq!(cloud.created.get(), 0);
}

/// SIGINT/SIGTERM: the run ends 'cancelled', its pod is deleted and recorded terminated. Mutation: leave the
/// status alone in `finalize_on_signal` and the run stays 'sweeping' (a zombie on the dashboard).
#[test]
fn a_signal_ends_the_run_cancelled_with_its_pod_terminated() {
    let db = Db::open(":memory:").unwrap();
    stored_sweep(
        &db,
        "run-1",
        &run_args(&[]),
        &[],
        &live_owner(),
        Some("pod-1"),
    );
    let cloud = FakePods::default();
    cloud.seed("pod-1", "poot-orch-x-run-1-a1", true);

    finalize_on_signal(&db, &cloud, "run-1", false).unwrap();

    assert_eq!(
        db.run_status("run-1").unwrap().as_deref(),
        Some("cancelled")
    );
    assert!(cloud.ids().is_empty());
    assert!(db.live_pods().unwrap().is_empty());
}

/// Even when the API refuses the delete the run is 'cancelled', so `reap` (which spares only unfinished
/// runs' pods) takes the pod.
#[test]
fn a_refused_delete_still_cancels_the_run() {
    let db = Db::open(":memory:").unwrap();
    stored_sweep(
        &db,
        "run-1",
        &run_args(&[]),
        &[],
        &live_owner(),
        Some("pod-1"),
    );
    let stuck = FakePods::refusing_deletes();
    stuck.seed("pod-1", "poot-orch-x-run-1-a1", true);

    finalize_on_signal(&db, &stuck, "run-1", false).unwrap();

    assert_eq!(
        db.run_status("run-1").unwrap().as_deref(),
        Some("cancelled")
    );
}

fn zombie_pass(db: &Db, cloud: &FakePods, now: u64) -> usize {
    let owner = live_owner();
    abandon_zombies(db, Some(cloud), now, 24 * 3600, |o| {
        if *o == owner {
            OwnerLiveness::Live
        } else {
            OwnerLiveness::Dead
        }
    })
    .unwrap()
}

/// A dead owner's run is abandoned when it has nothing to resume onto (its pod is gone) or is past the
/// resume window (its live pod is terminated); a dead owner's run with a live pod inside the window stays
/// resumable; a live owner's run is never touched. Mutation: also abandon live-owner runs (judge
/// `!= Unknown`) and the live-owner assertions go red.
#[test]
fn dead_owner_zombies_are_abandoned_and_live_owners_are_never_touched() {
    let db = Db::open(":memory:").unwrap();
    let args = run_args(&[]);
    // Started at epoch 1000; `now` is far past the window for the old ones, close for the fresh one.
    stored_sweep(
        &db,
        "run-1000-1",
        &args,
        &named_models(&["gone"]),
        &dead_owner(),
        Some("pod-gone"),
    );
    stored_sweep(
        &db,
        "run-1000-2",
        &args,
        &named_models(&["old"]),
        &dead_owner(),
        Some("pod-old"),
    );
    stored_sweep(
        &db,
        "run-1000-3",
        &args,
        &named_models(&["live"]),
        &live_owner(),
        Some("pod-live"),
    );
    stored_sweep(
        &db,
        "run-1000-4",
        &args,
        &named_models(&["bare"]),
        &dead_owner(),
        None,
    );
    stored_sweep(
        &db,
        "run-900000-5",
        &args,
        &named_models(&["fresh"]),
        &dead_owner(),
        Some("pod-fresh"),
    );
    let cloud = FakePods::default();
    for pod in ["pod-old", "pod-live", "pod-fresh"] {
        cloud.seed(pod, &format!("poot-orch-x-{pod}-a1"), true);
    }

    let n = zombie_pass(&db, &cloud, 900_100);

    let status = |id: &str| db.run_status(id).unwrap().unwrap();
    assert_eq!(status("run-1000-1"), "abandoned", "its pod is gone");
    assert_eq!(status("run-1000-2"), "abandoned", "past the window");
    assert_eq!(status("run-1000-4"), "abandoned", "no pod to resume onto");
    assert_eq!(
        status("run-1000-3"),
        "sweeping",
        "a live owner is never touched"
    );
    assert_eq!(
        status("run-900000-5"),
        "sweeping",
        "resumable inside the window"
    );
    assert_eq!(n, 3);
    let mut left = cloud.ids();
    left.sort();
    assert_eq!(
        left,
        ["pod-fresh", "pod-live"],
        "only the unowned old pod was terminated"
    );
}

/// A capacity wait inside one `run` makes no run rows of its own (the old per-attempt noise): one `run`
/// invocation is one run. Mutation: create a row per waiting pass and the count is more than one.
#[test]
fn a_capacity_wait_creates_exactly_one_run_row() {
    let db = Db::open(":memory:").unwrap();
    let args = run_args(&[]);
    let run = requested_run(&args, &named_models(&["m"]), "abc", "run-1".into());
    db.create_run_with_owner(&run, Some(&live_owner())).unwrap();
    let cloud = FakePods::default();
    cloud.refuse_creates.set(6);
    let clock = FakeClock::default();

    provision(
        &cloud,
        &args,
        "ssh-ed25519 AAAA",
        "run-1",
        &db,
        &clock,
        Duration::ZERO,
    )
    .unwrap();

    assert_eq!(clock.sleeps.borrow().len(), 3, "three passes waited");
    assert_eq!(db.recent_runs(10).unwrap().len(), 1);
    assert_eq!(cloud.ids().len(), 1);
}
fn floor_cfg<'a>(owner: &'a PodOwnerPrefix, floor: Option<&str>) -> ProvisionCfg<'a> {
    ProvisionCfg {
        min_cuda: floor.map(|f| f.parse().unwrap()),
        ..provision_cfg(owner, "run-1")
    }
}

fn provision_with(cloud: &FakePods, floor: Option<&str>) -> (String, FakeClock) {
    let owner = Db::open(":memory:").unwrap().pod_owner_prefix().unwrap();
    let clock = FakeClock::default();
    let pod = provision_pod(
        cloud,
        &floor_cfg(&owner, floor),
        &HashMap::new(),
        |_| {},
        &clock,
    )
    .unwrap();
    (pod.pod_id, clock)
}

/// A numeric floor: a 13.2 host passes a 13.0 floor, and 13.10 passes 13.9 (as numbers). Nothing is
/// terminated. Mutation: compare the version text and 13.10 against 13.9 goes red.
#[test]
fn a_pod_at_or_above_the_floor_is_kept_comparing_numbers() {
    for (reported, floor) in [
        ("13.2", "13.0"),
        ("13.0", "13.0"),
        ("13.10", "13.9"),
        ("12.8", "12.8"),
    ] {
        let cloud = FakePods::default();
        cloud
            .next_cuda
            .borrow_mut()
            .push_back(Some(reported.into()));
        let (id, clock) = provision_with(&cloud, Some(floor));
        assert_eq!(id, "fake-pod-1", "{reported} vs {floor}");
        assert!(cloud.deleted.borrow().is_empty(), "{reported} vs {floor}");
        assert!(clock.sleeps.borrow().is_empty());
    }
}

/// A pod below the floor is terminated at once and the next attempt continues (a short pause, no capacity
/// backoff); the second pod, at the floor, is kept. Mutation: keep a below-floor pod and the first assertion goes red.
#[test]
fn a_pod_below_the_floor_is_terminated_and_the_next_attempt_continues() {
    let cloud = FakePods::default();
    cloud
        .next_cuda
        .borrow_mut()
        .extend([Some("12.4".to_string()), Some("13.2".to_string())]);

    let (id, clock) = provision_with(&cloud, Some("13.0"));

    assert_eq!(id, "fake-pod-2", "the 12.4 pod is not the one kept");
    assert_eq!(*cloud.deleted.borrow(), ["fake-pod-1"]);
    assert_eq!(cloud.ids(), ["fake-pod-2"]);
    // The short fixed pause comes first; with one GPU type the pass then ends like any capacity miss, so the
    // ordinary backoff follows it.
    let sleeps = clock.sleeps.borrow();
    assert_eq!(sleeps[0], BELOW_FLOOR_PAUSE);
    assert_eq!(sleeps.len(), 2, "{sleeps:?}");
}

/// No floor is no filter and no check: a 12.4 pod is kept, and the API is not asked about its CUDA to decide.
#[test]
fn no_floor_means_no_filter_and_no_check() {
    let cloud = FakePods::default();
    cloud.next_cuda.borrow_mut().push_back(Some("11.8".into()));
    let (id, _) = provision_with(&cloud, None);
    assert_eq!(id, "fake-pod-1");
    assert!(cloud.deleted.borrow().is_empty());
    // And no CUDA list is ever sent to RunPod, floor or not.
    let cloud = FakePods::default();
    cloud.next_cuda.borrow_mut().push_back(Some("13.2".into()));
    provision_with(&cloud, Some("13.0"));
    assert!(
        cloud
            .bodies
            .borrow()
            .iter()
            .all(|b| b.get("allowedCudaVersions").is_none())
    );
}

/// A pod that reports no version when created is judged once it has a host (the endpoint is up): the floor is not
/// skipped just because the API was early. Here the first pod only reveals 12.4 on a later read.
/// Mutation: skip the second look and the below-floor pod is kept.
#[test]
fn a_pod_reporting_no_version_yet_is_checked_again_once_it_has_a_host() {
    let cloud = FakePods::default();
    cloud.late_cuda.borrow_mut().push_back(Some("12.4".into()));
    cloud
        .next_cuda
        .borrow_mut()
        .extend([None, Some("13.2".to_string())]);

    let (id, _) = provision_with(&cloud, Some("13.0"));

    assert_eq!(id, "fake-pod-2");
    assert_eq!(*cloud.deleted.borrow(), ["fake-pod-1"]);
}

/// An image's label is the default floor; the explicit flag wins; an image with no label has none.
#[test]
fn an_image_label_sets_the_default_floor_and_the_flag_overrides_it() {
    use crate::image_resolve::{ImageResolveError, MIN_CUDA_LABEL};
    struct Labels(BTreeMap<String, String>);
    impl ImageLabels for Labels {
        fn labels(&self, _: &str) -> Result<BTreeMap<String, String>, ImageResolveError> {
            Ok(self.0.clone())
        }
    }
    let labelled = Labels(BTreeMap::from([(
        MIN_CUDA_LABEL.to_string(),
        "13.0".to_string(),
    )]));
    let bare = Labels(BTreeMap::new());
    let v = |t: &str| Some(t.parse::<CudaVersion>().unwrap());
    assert_eq!(floor_for(None, "img", &labelled), v("13.0"));
    assert_eq!(floor_for(v("12.8"), "img", &labelled), v("12.8"));
    assert_eq!(floor_for(None, "img", &bare), None);
    assert_eq!(floor_for(v("13.2"), "img", &bare), v("13.2"));
}
/// A failure of this machine keeps the pod; so does `--keep-pod`; an ordinary failure or a clean run does not.
/// Mutation: treat a local fault like any failure (return only the flag) and the first case goes red.
#[test]
fn a_local_fault_keeps_the_pod_up() {
    let fault: Result<Outcome> = Err(LocalFault("unparseable".into()).into());
    assert!(keep_pod_after(&fault, false));
    let other: Result<Outcome> = Err(anyhow!("boom"));
    assert!(!keep_pod_after(&other, false));
    assert!(!keep_pod_after(&Ok(Outcome::Done), false));
    assert!(keep_pod_after(&Ok(Outcome::Done), true));
}

/// `--extend-set` finds the set of a one-repeat run, which has no `-r<N>` in its name.
#[test]
fn extending_the_set_of_a_one_repeat_run_is_found() {
    let tmp = unique_temp_dir("extend-one");
    let set = "run-1792632197-3202502";
    let models = vec![manifest_model("dense")];
    assert!(extension_set(&tmp, set, &models).is_err());
    let dir = tmp.join(
        gather::canonical_dir(&format!("{set}-dense"), Some("NVIDIA GeForce RTX 3090")).unwrap(),
    );
    std::fs::create_dir_all(&dir).unwrap();
    for file in ["env.json", "results.jsonl", "report.md"] {
        std::fs::write(dir.join(file), r#"{"gpu_name":"NVIDIA GeForce RTX 3090"}"#).unwrap();
    }
    assert_eq!(extension_set(&tmp, set, &models).unwrap(), set);
}

/// The results root is `$POOT_BENCH_RESULTS` when it is set, else `benchmarks/results` of the checkout; the harness's
/// recording tools (`results_root.py`) resolve the same setting. Mutation: ignore the setting and the
/// first assertion is red.
#[test]
fn the_results_root_follows_the_setting_else_the_checkout() {
    let repo = Path::new("/work/poot");
    assert_eq!(
        results_dir_in(repo, Some("/data/sets".into())),
        Path::new("/data/sets")
    );
    assert_eq!(
        results_dir_in(repo, None),
        Path::new("/work/poot/benchmarks/results")
    );
}

/// POOT-1683 (items 6 & 9): HTTP 403 skips that `(gpu, cloud)` candidate for 24 h in `denied_candidates` while
/// keeping going across remaining clouds and GPUs, a run does not fail as `Unrecoverable` merely because every
/// cloud refused with 403 (or because the first GPU in `--gpu-types` was refused in every cloud while a fallback
/// GPU remains), and `pod_ttl` / `sweep_pod_ttl` enforce the 12 h cap.
#[test]
fn a_403_skips_that_gpu_and_cloud_for_24h_and_never_fails_the_run_outright() {
    use crate::runpod::mock::{Mock, MockReply, POD_WITH_PRICE};

    // 1. `(RTX 3090, COMMUNITY)` answers 403: `--cloud all` falls through to `SECURE` in the same pass, a second
    //    run 1 h later skips `(RTX 3090, COMMUNITY)` locally without sending `POST /v2/pods` for it, and after
    //    24 h + 1 s `(RTX 3090, COMMUNITY)` is tried again and succeeds.
    let mock = Mock::start();
    {
        let mut state = mock.state.lock().unwrap();
        state.balance = Some(100.0);
        state.rented = Some(Vec::new());
        let mut deny_community = true;
        state.on_create = Some(Box::new(move |asked| {
            if deny_community
                && asked["gpu"]["id"] == "NVIDIA GeForce RTX 3090"
                && asked["cloud"] == "COMMUNITY"
            {
                deny_community = false;
                Some(MockReply::problem(403, "datacenter access denied"))
            } else {
                Some(MockReply::json(201, POD_WITH_PRICE))
            }
        }));
    }
    let db = Db::open(":memory:").unwrap();
    let clock = WallClock::start();
    let guard = SpendGuard::new(
        RunPod::with_base("key".into(), mock.base.clone()).unwrap(),
        &db,
        SpendPolicy {
            budget_usd: 50.0,
            max_burn_usd_per_hour: 5.0,
            max_pod_age: Duration::from_secs(3600),
        },
        SpendLimits::for_jobs(4),
        || clock.now.get(),
    );
    let owner = db.pod_owner_prefix().unwrap();
    let cfg = ProvisionCfg {
        cloud: CloudChoice::All,
        poll_interval: Duration::from_millis(1),
        ..cfg_3090(&owner, "run-1")
    };
    let p1 = provision_pod(&guard, &cfg, &HashMap::new(), |_| {}, &clock).unwrap();
    assert_eq!(p1.placement.cloud, CloudType::Secure);
    assert_eq!(
        mock.state.lock().unwrap().create_bodies.len(),
        2,
        "tried COMMUNITY (403), then rented SECURE"
    );

    // 1 h later: `(RTX 3090, COMMUNITY)` is still inside its 24 h skip, so `SpendGuard` skips it before POST!
    clock.now.set(clock.now.get() + 3600);
    guard.delete_pod(&p1.pod_id).unwrap();
    let cfg2 = ProvisionCfg {
        run_id: "run-2",
        ..cfg
    };
    let p2 = provision_pod(&guard, &cfg2, &HashMap::new(), |_| {}, &clock).unwrap();
    assert_eq!(p2.placement.cloud, CloudType::Secure);
    assert_eq!(
        mock.state.lock().unwrap().create_bodies.len(),
        3,
        "COMMUNITY skipped locally from denied_candidates within 24 h"
    );

    // Past 24 h: `(RTX 3090, COMMUNITY)` is eligible again and rents on COMMUNITY!
    clock.now.set(clock.now.get() + 23 * 3600 + 1);
    guard.delete_pod(&p2.pod_id).unwrap();
    let cfg3 = ProvisionCfg {
        run_id: "run-3",
        ..cfg
    };
    let p3 = provision_pod(&guard, &cfg3, &HashMap::new(), |_| {}, &clock).unwrap();
    assert_eq!(p3.placement.cloud, CloudType::Community);
    assert_eq!(mock.state.lock().unwrap().create_bodies.len(), 4);
    guard.delete_pod(&p3.pod_id).unwrap();

    // 2. Every cloud of a 1-GPU run answering 403 does NOT fail as `Unrecoverable`: it waits (sending no further
    //    `POST /v2/pods` during the 24 h skip) until `--give-up-after-min` cancels cleanly.
    let all_denied = Mock::start();
    {
        let mut state = all_denied.state.lock().unwrap();
        state.balance = Some(100.0);
        state.create = (
            403,
            r#"{"title":"Forbidden","status":403,"detail":"tier denied"}"#.into(),
        );
    }
    let db_denied = Db::open(":memory:").unwrap();
    let clock_denied = WallClock::start();
    let guard_denied = SpendGuard::new(
        RunPod::with_base("key".into(), all_denied.base.clone()).unwrap(),
        &db_denied,
        SpendPolicy {
            budget_usd: 50.0,
            max_burn_usd_per_hour: 5.0,
            max_pod_age: Duration::from_secs(3600),
        },
        SpendLimits::STANDARD,
        || clock_denied.now.get(),
    );
    let owner_denied = db_denied.pod_owner_prefix().unwrap();
    let cfg_denied = ProvisionCfg {
        cloud: CloudChoice::All,
        give_up_after: Some(Duration::from_secs(60)),
        ..cfg_3090(&owner_denied, "run-denied")
    };
    let ended = provision_pod(
        &guard_denied,
        &cfg_denied,
        &HashMap::new(),
        |_| {},
        &clock_denied,
    )
    .unwrap_err();
    assert!(
        ended.downcast_ref::<Cancelled>().is_some(),
        "every cloud answering 403 must wait until give-up, not fail Unrecoverable: {ended:#}"
    );
    assert_eq!(
        all_denied.count("POST /v2/pods"),
        2,
        "later passes during the 24 h skip sent zero extra POSTs"
    );

    // 3. Multi-GPU (`RTX 3090, RTX A5000`): even if every cloud of `RTX 3090` refuses outright (400 or 403), the
    //    run moves on to `RTX A5000` and rents it instead of aborting on the first GPU!
    let fallback_mock = Mock::start();
    {
        let mut state = fallback_mock.state.lock().unwrap();
        state.balance = Some(100.0);
        state.rented = Some(Vec::new());
        state.extra_gpus.push(
            r#"{"id":"NVIDIA RTX A5000","name":"RTX A5000","secure":true,"community":true,"price":{"community":0.25,"secure":0.30}}"#
                .to_string(),
        );
        state.on_create = Some(Box::new(|asked| {
            if asked["gpu"]["id"] == "NVIDIA GeForce RTX 3090" {
                Some(MockReply::problem(400, "GPU type unavailable in region"))
            } else {
                Some(MockReply::json(201, POD_WITH_PRICE))
            }
        }));
    }
    let db_fb = Db::open(":memory:").unwrap();
    let clock_fb = WallClock::start();
    let guard_fb = SpendGuard::new(
        RunPod::with_base("key".into(), fallback_mock.base.clone()).unwrap(),
        &db_fb,
        SpendPolicy {
            budget_usd: 50.0,
            max_burn_usd_per_hour: 5.0,
            max_pod_age: Duration::from_secs(3600),
        },
        SpendLimits::STANDARD,
        || clock_fb.now.get(),
    );
    let owner_fb = db_fb.pod_owner_prefix().unwrap();
    let cfg_fb = ProvisionCfg {
        gpu_types: "NVIDIA GeForce RTX 3090, NVIDIA RTX A5000",
        cloud: CloudChoice::All,
        poll_interval: Duration::from_millis(1),
        ..cfg_3090(&owner_fb, "run-fallback")
    };
    let rented_fb = provision_pod(&guard_fb, &cfg_fb, &HashMap::new(), |_| {}, &clock_fb).unwrap();
    assert_eq!(rented_fb.placement.cloud, CloudType::Community);
    assert_eq!(fallback_mock.count("POST /v2/pods"), 3);

    // 4. `pod_ttl` and `sweep_pod_ttl` clamp to 12 h even when flags ask for > 12 h.
    assert_eq!(
        pod_ttl(&exec_args_with(&["--cmd", "true", "--pod-ttl", "1500"])),
        Duration::from_secs(12 * 3600)
    );
    assert_eq!(
        sweep_pod_ttl(&run_args(&["--repeats", "5"]), 4),
        Duration::from_secs(12 * 3600)
    );
}

/// POOT-1683 (item 5, workflow integration): a 429 during provisioning pauses only for `Retry-After` without
/// recording class capacity backoff (`waiting(pass)` is not called), and a 401 on `get_pod` while waiting for the
/// SSH endpoint latches `HaltKind::Key` and fails `Unrecoverable` immediately instead of polling out `timeout_s`.
#[test]
fn provisioning_pauses_on_429_without_class_backoff_and_aborts_on_get_pod_401() {
    use crate::runpod::RateClock;
    use crate::runpod::mock::{Mock, MockReply};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicI64, Ordering};

    struct SharedVirtualClock(Arc<AtomicI64>);
    impl Clock for SharedVirtualClock {
        fn now(&self) -> crate::clock::Timestamp {
            crate::clock::Timestamp::from_secs(self.0.load(Ordering::SeqCst))
        }
        fn monotonic(&self) -> crate::clock::Tick {
            crate::clock::Tick::from_secs((self.0.load(Ordering::SeqCst) - 1_000_000).max(0) as u64)
        }
        fn sleep_until(&self, target: crate::clock::Tick) {
            let delta = target
                .saturating_duration_since(self.monotonic())
                .as_millis()
                .div_ceil(1000);
            if delta > 0 {
                self.0.fetch_add(delta as i64, Ordering::SeqCst);
            }
        }
    }
    impl RateClock for SharedVirtualClock {
        fn now_ms(&self) -> u64 {
            (self.0.load(Ordering::SeqCst) - 1_000_000).max(0) as u64 * 1000
        }
        fn sleep(&self, d: Duration) {
            let secs = i64::try_from(d.as_millis().div_ceil(1000)).unwrap_or(i64::MAX);
            self.0.fetch_add(secs.max(1), Ordering::SeqCst);
        }
    }

    let now = Arc::new(AtomicI64::new(1_000_000));
    let rate_clock = Arc::new(SharedVirtualClock(Arc::clone(&now)));
    let prov_clock = SharedVirtualClock(Arc::clone(&now));
    let mock = Mock::start();
    {
        let mut state = mock.state.lock().unwrap();
        state.balance = Some(100.0);
        state.rented = Some(Vec::new());
        state
            .next_create_replies
            .push_back(MockReply::rate_limited(Some("6"), "burst limit"));
    }
    let db = Db::open(":memory:").unwrap();
    let guard_now = Arc::clone(&now);
    let guard = SpendGuard::new(
        RunPod::with_base_and_clock("key".into(), mock.base.clone(), rate_clock).unwrap(),
        &db,
        SpendPolicy {
            budget_usd: 50.0,
            max_burn_usd_per_hour: 5.0,
            max_pod_age: Duration::from_secs(3600),
        },
        SpendLimits::STANDARD,
        move || guard_now.load(Ordering::SeqCst),
    );
    let owner = db.pod_owner_prefix().unwrap();
    let cfg = ProvisionCfg {
        poll_interval: Duration::from_millis(1),
        ..cfg_3090(&owner, "run-429")
    };
    let backoff_passes = std::cell::RefCell::new(Vec::new());
    let pod = provision_pod(
        &guard,
        &cfg,
        &HashMap::new(),
        |pass| backoff_passes.borrow_mut().push(pass),
        &prov_clock,
    )
    .unwrap();
    assert_eq!(
        *backoff_passes.borrow(),
        Vec::<u32>::new(),
        "429 must not trigger class capacity backoff"
    );
    assert_eq!(
        prov_clock.elapsed(),
        Duration::from_secs(6),
        "elapsed virtual time equals Retry-After (6s) with no 20s backoff"
    );
    guard.delete_pod(&pod.pod_id).unwrap();

    // Now return 401 on `GET /v2/pods/{id}` right after create (`pod_cuda_verdict`): latches `Key` and fails immediately.
    mock.state
        .lock()
        .unwrap()
        .next_gets
        .push_back(MockReply::problem(401, "key revoked after create"));
    let cfg_401 = ProvisionCfg {
        run_id: "run-get-401",
        timeout_s: 600,
        poll_interval: Duration::from_millis(1),
        ..cfg_3090(&owner, "run-get-401")
    };
    let err = provision_pod(&guard, &cfg_401, &HashMap::new(), |_| {}, &prov_clock).unwrap_err();
    assert!(
        err.downcast_ref::<Unrecoverable>().is_some(),
        "401 on post-create get_pod must fail Unrecoverable immediately: {err:#}"
    );
    let halt = db
        .halt_history()
        .unwrap()
        .pop()
        .expect("401 latched Key halt");
    assert_eq!(halt.halt.kind, HaltKind::Key);

    // Clear the halt and verify 401 inside `wait_for_ssh_endpoint`'s poll loop also aborts immediately.
    db.clear_halt_by_id(halt.id, "rotated key", now.load(Ordering::SeqCst))
        .unwrap();
    {
        let mut state = mock.state.lock().unwrap();
        state.next_gets.push_back(MockReply::json(
            200,
            r#"{"id":"pod-4","name":"p","status":"STARTING","cost":0.22}"#,
        ));
        state
            .next_gets
            .push_back(MockReply::problem(401, "key revoked mid-boot"));
    }
    let cfg_401_poll = ProvisionCfg {
        run_id: "run-poll-401",
        timeout_s: 600,
        poll_interval: Duration::from_millis(1),
        ..cfg_3090(&owner, "run-poll-401")
    };
    let err_poll =
        provision_pod(&guard, &cfg_401_poll, &HashMap::new(), |_| {}, &prov_clock).unwrap_err();
    assert!(
        err_poll.downcast_ref::<Unrecoverable>().is_some(),
        "401 on endpoint-poll get_pod must fail Unrecoverable immediately: {err_poll:#}"
    );
    assert_eq!(
        db.spend_halt().unwrap().map(|h| h.kind),
        Some(HaltKind::Key)
    );
}

/// POOT-1684 (item 2): when a sweep (`run-1`) is hard-killed (`dead_owner`) while a create intent is open, so
/// no pod-side TTL was armed, standalone `reap` and `reconcile` both adopt the pod as `reaping` without
/// attaching it to `run-1` and delete it at once (and `reconcile` latches a `teardown` halt naming `pod_id` if
/// `DELETE` fails while the ledger still counts the pod as live).
/// Mutation: attach the pod to `run-1` in `intent_created` despite `dead_owner` and both `reap` and `reconcile`
/// leave `pod-1` running.
#[test]
fn a_hard_killed_sweeps_unresolved_create_is_deleted_by_reap_and_reconcile() {
    let args = run_args(&[]);

    // 1. Plain `reap` (`force = false`) adopts the pod into the ledger and deletes it instead of sparing it.
    let db_reap = Db::open(":memory:").unwrap();
    stored_sweep(&db_reap, "run-1", &args, &[], &dead_owner(), None);
    let sent_at = now_secs() - 300;
    let intent = ledger_intent(&db_reap, "run-1", sent_at);
    let name = db_reap.pod_owner_prefix().unwrap().intent_name(intent);
    let cloud_reap = FakePods::default();
    cloud_reap.seed("pod-dead-reap", &name, true);

    assert_eq!(reap(&db_reap, &cloud_reap, false).unwrap(), 1);
    assert_eq!(*cloud_reap.deleted.borrow(), ["pod-dead-reap"]);
    assert_eq!(db_reap.pod_id_for_run("run-1").unwrap(), None);
    assert_eq!(pod_status(&db_reap, "pod-dead-reap"), "terminated");
    assert!(db_reap.spend_unconfirmed_pods().unwrap().is_empty());

    // 2. `reconcile` adopts the pod, latches a `teardown` halt with `halts.pod_id` if `DELETE` is refused, and
    // deletes it once `DELETE` succeeds.
    let db_rec = Db::open(":memory:").unwrap();
    stored_sweep(&db_rec, "run-1", &args, &[], &dead_owner(), None);
    let intent_rec = ledger_intent(&db_rec, "run-1", sent_at);
    let name_rec = db_rec.pod_owner_prefix().unwrap().intent_name(intent_rec);
    let cloud_rec = FakePods::refusing_deletes();
    cloud_rec.seed("pod-dead-rec", &name_rec, true);

    let err = reconcile(&db_rec, &cloud_rec).unwrap_err();
    assert!(format!("{err:#}").contains("pod-dead-rec"), "{err:#}");
    assert_eq!(db_rec.pod_id_for_run("run-1").unwrap(), None);
    assert_eq!(pod_status(&db_rec, "pod-dead-rec"), "reaping");
    let halt = db_rec.spend_halt().unwrap().expect("teardown halt latched");
    assert_eq!(halt.kind, HaltKind::Teardown);
    assert_eq!(halt.pod_id.as_deref(), Some("pod-dead-rec"));

    cloud_rec.refuse_delete.set(false);
    reconcile(&db_rec, &cloud_rec).unwrap();
    assert_eq!(*cloud_rec.deleted.borrow(), ["pod-dead-rec"]);
    assert_eq!(pod_status(&db_rec, "pod-dead-rec"), "terminated");
    assert!(db_rec.spend_unconfirmed_pods().unwrap().is_empty());
}

/// POOT-1684 (item 7 / R5): signal teardown (`exec_signal_teardown`, `finalize_on_signal`, and opening an
/// already-WAL `state.db` in the signal handler) sends the pod `DELETE` BEFORE acquiring any SQLite write lock,
/// and `warn_unresolved_creates` is purely read-only, so a contending database writer holding `BEGIN IMMEDIATE`
/// cannot delay pod deletion by the 10 s `busy_timeout`.
/// Mutation: write `set_status`, `pod_owner_prefix` (`INSERT OR IGNORE`), or unconditional `PRAGMA
/// journal_mode=WAL` before `delete_pod_confirmed` and the teardown blocks on the contender's write lock.
#[test]
fn signal_teardown_sends_delete_before_waiting_on_a_contending_db_writer() {
    struct DeleteWhileLocked<'a> {
        db_path: &'a std::path::Path,
        contender: RefCell<Option<rusqlite::Connection>>,
        deleted: RefCell<Vec<String>>,
    }

    impl PodApi for DeleteWhileLocked<'_> {
        fn get_pod(&self, _id: &str) -> Result<Pod> {
            unimplemented!()
        }
        fn list_pods(&self) -> Result<Vec<Pod>> {
            unimplemented!()
        }
        fn gpu_catalog(&self) -> Result<GpuCatalog> {
            unimplemented!()
        }
        fn delete_pod(&self, id: &str) -> Result<()> {
            // Prove the contender STILL holds the exclusive SQLite write lock at the moment `DELETE` is sent.
            let probe = rusqlite::Connection::open(self.db_path).unwrap();
            probe.busy_timeout(Duration::ZERO).unwrap();
            let busy = probe.execute_batch("BEGIN IMMEDIATE");
            assert!(
                busy.is_err(),
                "SQLite write lock was already released before DELETE of {id}"
            );
            self.deleted.borrow_mut().push(id.to_string());
            // Release the contender lock now so post-DELETE bookkeeping commits immediately.
            let contender = self
                .contender
                .borrow_mut()
                .take()
                .expect("contender held lock");
            contender.execute_batch("ROLLBACK").unwrap();
            Ok(())
        }
    }

    let dir = unique_temp_dir("r5-signal-delete-order");
    let db_path = dir.join("state.db");
    let state_db = db_path.to_str().unwrap();
    let logpath = dir.join("signal.log");
    set_log_sink(&logpath);

    let owner = {
        let setup = Db::open(state_db).unwrap();
        let owner = setup.pod_owner_prefix().unwrap();
        setup.create_run(&exec_run("exec-1")).unwrap();
        let i_exec = ledger_intent(&setup, "exec-1", now_secs() - 60);
        setup
            .intent_created(i_exec, "pod-exec", 0.22, now_secs() - 50)
            .unwrap();
        let _open_exec = ledger_intent(&setup, "exec-1", now_secs() - 10);

        setup
            .create_run(&sweep_run("run-1", "sweeping", None))
            .unwrap();
        let i_sweep = ledger_intent(&setup, "run-1", now_secs() - 60);
        setup
            .intent_created(i_sweep, "pod-sweep", 0.22, now_secs() - 50)
            .unwrap();
        let _open_sweep = ledger_intent(&setup, "run-1", now_secs() - 10);
        owner
    };

    // 1. `exec_signal_teardown` on a freshly opened `Db` while another writer holds `BEGIN IMMEDIATE`.
    let contender_exec = rusqlite::Connection::open(&db_path).unwrap();
    contender_exec.execute_batch("BEGIN IMMEDIATE").unwrap();
    #[expect(
        clippy::disallowed_methods,
        reason = "legacy busy-timeout test measures real wall elapsed time"
    )]
    let start = std::time::Instant::now();
    let hdb_exec = Db::open(state_db).unwrap();
    let api_exec = DeleteWhileLocked {
        db_path: &db_path,
        contender: RefCell::new(Some(contender_exec)),
        deleted: RefCell::new(Vec::new()),
    };
    exec_signal_teardown(&hdb_exec, &api_exec, "exec-1", false).unwrap();
    assert!(
        start.elapsed() < Duration::from_secs(2),
        "exec signal teardown waited on busy_timeout: {:?}",
        start.elapsed()
    );
    assert_eq!(*api_exec.deleted.borrow(), ["pod-exec"]);

    // 2. `finalize_on_signal` on a freshly opened `Db` while another writer holds `BEGIN IMMEDIATE`.
    let contender_sweep = rusqlite::Connection::open(&db_path).unwrap();
    contender_sweep.execute_batch("BEGIN IMMEDIATE").unwrap();
    #[expect(
        clippy::disallowed_methods,
        reason = "legacy busy-timeout test measures real wall elapsed time"
    )]
    let start_sweep = std::time::Instant::now();
    let hdb_sweep = Db::open(state_db).unwrap();
    let api_sweep = DeleteWhileLocked {
        db_path: &db_path,
        contender: RefCell::new(Some(contender_sweep)),
        deleted: RefCell::new(Vec::new()),
    };
    finalize_on_signal(&hdb_sweep, &api_sweep, "run-1", false).unwrap();
    assert!(
        start_sweep.elapsed() < Duration::from_secs(2),
        "sweep signal teardown waited on busy_timeout: {:?}",
        start_sweep.elapsed()
    );
    assert_eq!(*api_sweep.deleted.borrow(), ["pod-sweep"]);

    let logged = std::fs::read_to_string(&logpath).unwrap();
    assert_may_be_billing(&logged, &owner.intent_name(2));
    assert_may_be_billing(&logged, &owner.intent_name(4));
    assert!(hdb_sweep.spend_unconfirmed_pods().unwrap().is_empty());
}

/// POOT-1684 (item 8 / R6): when `halt --now` deletes a ledger pod by id in `delete_known` and Runpod's lagging
/// list still shows that pod (whose second `DELETE` answers 404 -> `Ok(())` in `delete_listed`), `halt --now`
/// counts the pod once, not twice.
/// Mutation: sum `delete_known` and `pass.confirmed` counts instead of deduplicating pod ids.
#[test]
fn halt_now_counts_a_pod_deleted_by_id_and_still_listed_once() {
    struct LaggingList<'a> {
        inner: &'a FakePods,
        stale_pod: RefCell<Option<Pod>>,
    }
    impl PodApi for LaggingList<'_> {
        fn get_pod(&self, id: &str) -> Result<Pod> {
            self.inner.get_pod(id)
        }
        fn list_pods(&self) -> Result<Vec<Pod>> {
            let mut pods = self.inner.list_pods()?;
            if let Some(pod) = self.stale_pod.borrow_mut().take() {
                pods.push(pod);
            }
            Ok(pods)
        }
        fn gpu_catalog(&self) -> Result<GpuCatalog> {
            self.inner.gpu_catalog()
        }
        fn delete_pod(&self, id: &str) -> Result<()> {
            let _ = self.inner.delete_pod(id);
            Ok(())
        }
    }

    let db = Db::open(":memory:").unwrap();
    let owner = db.pod_owner_prefix().unwrap();
    pod_known_past_the_grace(&db, "pod-once");
    let inner = FakePods::default();
    inner.seed("pod-once", &owner.intent_name(1), true);
    let lagging = LaggingList {
        inner: &inner,
        stale_pod: RefCell::new(Some(Pod {
            id: "pod-once".into(),
            name: owner.intent_name(1),
            status: PodStatus::Running,
            ssh: Default::default(),
            cuda_version: None,
            cost_per_hr: Some(0.22),
            created_at: None,
        })),
    };

    assert_eq!(halt_now(&db, &lagging, &FakeClock::default()).unwrap(), 1);
}

/// POOT-1684 (item 10 / R2 fix report + F2): `ledger.delete_confirmed` persists whether Runpod ever accepted a
/// `DELETE` of each ledger pod, distinct from `deleted_at` (which `reconcile` / `status` also set when a list
/// omits a pod past the listing grace). Thus:
/// 1. If `reconcile` already marked an omitted pod gone (`deleted_at IS NOT NULL`, `delete_confirmed = 0`),
///    `halt --now` still sends `DELETE` by id even when the list stays empty; and
/// 2. If a first `halt --now` is interrupted after a refused `DELETE` (even after `reconcile_listed` marked the
///    pod gone in `ledger`), a fresh `halt --now` invocation on the same state database still sends `DELETE` by
///    id and waits until confirmed.
///
/// Mutation: read `deleted_at IS NULL` instead of `delete_confirmed = 0` in `spend_unconfirmed_pods`.
#[test]
fn halt_now_deletes_unconfirmed_ledger_pods_after_reconcile_omission_or_interrupted_rerun() {
    let dir = unique_temp_dir("r2-f2-durable-delete-confirmed");
    let db_path = dir.join("state.db");
    let state_db = db_path.to_str().unwrap();

    // 1. `reconcile` marks an omitted pod gone in `ledger`, then `halt --now` runs against an empty list.
    let db = Db::open(state_db).unwrap();
    pod_known_past_the_grace(&db, "omitted-by-reconcile");
    let cloud = FakePods::default();
    reconcile(&db, &cloud).unwrap();
    assert!(
        db.spend_live_pods().unwrap().is_empty(),
        "reconcile marked omitted-by-reconcile gone in ledger"
    );
    assert_eq!(
        db.spend_unconfirmed_pods().unwrap(),
        ["omitted-by-reconcile"],
        "list omission must not mark delete_confirmed"
    );
    assert_eq!(halt_now(&db, &cloud, &FakeClock::default()).unwrap(), 1);
    assert_eq!(*cloud.deleted.borrow(), ["omitted-by-reconcile"]);
    assert!(db.spend_unconfirmed_pods().unwrap().is_empty());
    assert_eq!(halt_now(&db, &cloud, &FakeClock::default()).unwrap(), 0);

    // 2. Interrupted `halt --now` after a refused delete + list omission, followed by a rerun in a fresh Db.
    struct InterruptOnSleep;
    impl Clock for InterruptOnSleep {
        fn now(&self) -> crate::clock::Timestamp {
            crate::clock::Timestamp::from_secs(0)
        }
        fn monotonic(&self) -> crate::clock::Tick {
            crate::clock::Tick::ZERO
        }
        fn sleep_until(&self, _target: crate::clock::Tick) {
            std::panic::panic_any("simulated SIGINT during halt --now wait");
        }
    }

    pod_known_past_the_grace(&db, "interrupted-pod");
    drop(db);
    let first_db = Db::open(state_db).unwrap();
    let refusing_cloud = FakePods::refusing_deletes();
    let interrupted = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        halt_now(&first_db, &refusing_cloud, &InterruptOnSleep)
    }));
    assert!(interrupted.is_err(), "first run was interrupted on sleep");
    assert!(
        first_db.spend_live_pods().unwrap().is_empty(),
        "first pass's reconcile_listed already set deleted_at on the omitted pod"
    );
    drop(first_db);

    let rerun_db = Db::open(state_db).unwrap();
    let rerun_cloud = FakePods::default();
    rerun_cloud.refuse_next_deletes.set(1);
    let clock = FakeClock::default();
    assert_eq!(halt_now(&rerun_db, &rerun_cloud, &clock).unwrap(), 1);
    assert_eq!(*rerun_cloud.deleted.borrow(), ["interrupted-pod"]);
    assert_eq!(clock.sleeps.borrow().len(), 1);
    assert!(rerun_db.spend_unconfirmed_pods().unwrap().is_empty());
}

/// POOT-1684 (item 10 / F3): when reading `ledger` fails transiently inside `halt_pass`, `halt --now` returns
/// the error from `halt_pass` without reconciling `pods` or declaring completion, then deletes the unseen ledger
/// pod on the next pass once `ledger` can be read again.
/// Mutation: swallow the `remember_unconfirmed` error in `halt_pass` and treat an unreadable ledger as empty.
#[test]
fn halt_now_does_not_reconcile_or_finish_when_the_ledger_cannot_be_read() {
    struct HealsLedgerOnSleep<'a> {
        db: &'a Db,
        cloud: &'a FakePods,
        healed: Cell<bool>,
    }
    impl Clock for HealsLedgerOnSleep<'_> {
        fn now(&self) -> crate::clock::Timestamp {
            crate::clock::Timestamp::from_secs(0)
        }
        fn monotonic(&self) -> crate::clock::Tick {
            crate::clock::Tick::ZERO
        }
        fn sleep_until(&self, _target: crate::clock::Tick) {
            assert!(!self.healed.replace(true), "should heal after one sleep");
            assert!(
                self.cloud.deleted.borrow().is_empty(),
                "ledger was unreadable before sleep"
            );
            assert_eq!(
                self.db.run_status("exec-1").unwrap().as_deref(),
                Some("running"),
                "halt_pass must return the ledger read error before touching claims or reconciling"
            );
            assert_ne!(
                pod_status(self.db, "unseen-pod"),
                "terminated",
                "halt_pass must not reconcile pods while ledger is unreadable"
            );
            self.db.break_ledger_reads(false);
        }
    }

    let db = Db::open(":memory:").unwrap();
    db.create_run_with_owner(&exec_run("exec-1"), Some(&live_owner()))
        .unwrap();
    db.create_run(&sweep_run("run-1", "done", None)).unwrap();
    pod_known_past_the_grace(&db, "unseen-pod");
    db.break_ledger_reads(true);
    let cloud = FakePods::default();
    let clock = HealsLedgerOnSleep {
        db: &db,
        cloud: &cloud,
        healed: Cell::new(false),
    };

    assert_eq!(halt_now(&db, &cloud, &clock).unwrap(), 1);
    assert!(clock.healed.get());
    assert_eq!(*cloud.deleted.borrow(), ["unseen-pod"]);
    assert_eq!(pod_status(&db, "unseen-pod"), "terminated");
}
