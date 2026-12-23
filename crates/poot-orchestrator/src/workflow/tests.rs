use super::build::{
    POD_GLIBC_TARGET, RUNNER_BIN, RunnerBuildShaError, build_runner_artifact,
    build_runner_artifact_for_mode, verify_runner_build_sha,
};
use super::*;
use crate::cli::{Cli, CloudChoice, Command, RunArgs};
use crate::db::bench::BenchJobPayload;
use crate::db::{GpuClassConfig, JobKind, JobState, NewIntent, PoolJob};
use crate::gather;
use crate::image_resolve::{DigestResolver, ImageResolveError, pinned_digest};
use crate::manifest::{ManifestGpuClass, Model, parse_manifest};
use crate::plan::{PlanFile, PlannedJob};
use crate::runpod::{CloudType, CreateError, PodSsh, PodStatus, SshEndpoint};
use clap::Parser as _;
use std::cell::{Cell, RefCell};
use std::time::{SystemTime, UNIX_EPOCH};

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
    fn list_pods(&self) -> Result<Vec<Pod>> {
        if self.refuse_list.get() {
            return Err(anyhow!("list_pods failed (503): unavailable"));
        }
        Ok(self.cloud.borrow().iter().map(Self::to_pod).collect())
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
    fn create_pod(
        &self,
        spec: &CreateSpec<'_>,
    ) -> std::result::Result<Pod, crate::runpod::SpendError> {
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
}

/// How Runpod's 400 says no machine matches.
const NO_CAPACITY: &str =
    "Bad Request: There are no longer any instances available with the requested specifications.";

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
    fn list_pods(&self) -> Result<Vec<Pod>> {
        self.cloud.list_pods()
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

/// `halt --now` deletes only what is this database's: the pods of its ledger, by id, and listed pods under its
/// owner prefix. A pod of another database, an unrelated pod and a pod record the ledger does not have are
/// left alone. Mutation: seed the deletes by id from the pod records and the recorded stranger is deleted.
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

/// SC-002 (`run` teardown): a refused delete returns the error, the pod record stays `busy`
/// and the run keeps its phase. The control confirms the same call terminates the pod and finishes
/// the run. `let _ = delete_pod(..)` records the pod terminated and the run done.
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

/// A mocked registry: it answers every tag with one digest, or refuses, and records what it was asked.
struct MockRegistry {
    answer: Result<&'static str, ImageResolveError>,
    asked: RefCell<Vec<String>>,
}

impl MockRegistry {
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

const OLD_CREATED: &str = "2026-01-01T00:00:00Z";
const OLD_UPDATED: &str = "2026-01-02T00:00:00Z";

/// A pod record old enough to be past the listing grace, in `status`, with known timestamps.
fn aged_pod(db: &Db, id: &str, status: &str) {
    db.create_pod_record(id, "RTX 3090", "COMMUNITY", Some(0.22), "img")
        .unwrap();
    db.set_pod_status(id, status).unwrap();
    db.set_pod_times(id, OLD_CREATED, OLD_UPDATED).unwrap();
}

/// The class `ledger_intent` creates intents under, registered so `intent_created` can adopt its pod
/// into the pool (design 5.7: invariant 2 holds only when `gpu_classes` knows the class).
fn register_rtx3090_class(db: &Db) {
    db.upsert_gpu_class(
        &GpuClassConfig {
            id: "NVIDIA GeForce RTX 3090".to_string(),
            gpu_types: vec!["NVIDIA GeForce RTX 3090".to_string()],
            clouds: vec!["SECURE".to_string()],
            image: "img".to_string(),
            container_disk_gb: 40,
            gpu_count: 1,
            min_cuda: None,
            max_price_per_hour: None,
            idle_ttl_secs: 900,
            boot_deadline_secs: 900,
            max_age_secs: 43_200,
            data_centers: Vec::new(),
            env: HashMap::new(),
            min_uplink_mbps: 1.0,
        },
        now_secs(),
    )
    .unwrap();
}

fn pod_status(db: &Db, id: &str) -> String {
    db.pod_record(id).unwrap().unwrap().status
}

/// A scratch directory and what is in it are gone when it is dropped.
#[test]
fn scratch_is_removed_on_drop() {
    let scratch = Scratch::new("drop").unwrap();
    let dir = scratch.path().to_path_buf();
    std::fs::write(scratch.runner(), "x").unwrap();
    assert!(scratch.runner().exists());
    drop(scratch);
    assert!(!dir.exists());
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

/// With `cargo-zigbuild` enabled, the runner build targets Ubuntu 24.04's glibc 2.39
/// (`x86_64-unknown-linux-gnu.2.39`) via `cargo zigbuild`; without it, it falls back to plain
/// `cargo build --release --message-format=json`.
#[test]
fn runner_build_args_target_pod_glibc_with_zigbuild_and_fall_back_without() {
    use std::os::unix::fs::PermissionsExt;

    let dir = unique_temp_dir("runner-zigbuild-args");
    let runner_dir = dir.join("runner");
    std::fs::create_dir_all(&runner_dir).unwrap();
    let manifest = runner_dir.join("Cargo.toml");
    std::fs::write(&manifest, "").unwrap();
    let built = dir.join(RUNNER_BIN);
    std::fs::write(&built, "fresh").unwrap();

    let args_log = dir.join("cargo-args.txt");
    let script = dir.join("recording-cargo");
    let messages = artifact_message(&manifest, &built);
    std::fs::write(
        &script,
        format!(
            "#!/bin/sh\n\
             printf '%s\\n' \"$@\" > \"{}\"\n\
             cat <<'JSON'\n{messages}\nJSON\n",
            args_log.display()
        ),
    )
    .unwrap();
    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();

    let got = build_runner_artifact_for_mode(script.to_str().unwrap(), &runner_dir, true).unwrap();
    assert_eq!(got, built);
    let zigbuild_argv: Vec<String> = std::fs::read_to_string(&args_log)
        .unwrap()
        .lines()
        .map(str::to_string)
        .collect();
    assert_eq!(
        zigbuild_argv,
        [
            "zigbuild",
            "--release",
            "--target",
            POD_GLIBC_TARGET,
            "--message-format=json",
        ]
    );
    assert_eq!(POD_GLIBC_TARGET, "x86_64-unknown-linux-gnu.2.39");

    let got = build_runner_artifact_for_mode(script.to_str().unwrap(), &runner_dir, false).unwrap();
    assert_eq!(got, built);
    let plain_argv: Vec<String> = std::fs::read_to_string(&args_log)
        .unwrap()
        .lines()
        .map(str::to_string)
        .collect();
    assert_eq!(plain_argv, ["build", "--release", "--message-format=json"]);

    std::fs::remove_dir_all(&dir).unwrap();
}

/// `build_runner_artifact_for_mode` strips inherited `POOT_BUILD_SHA` and `POOT_CHECKOUT_ROOT` so a
/// caller's environment cannot collide with a worktree ref build.
#[test]
fn runner_build_strips_inherited_build_identity_env_vars() {
    use std::os::unix::fs::PermissionsExt;

    let dir = unique_temp_dir("runner-strip-env");
    let runner_dir = dir.join("runner");
    std::fs::create_dir_all(&runner_dir).unwrap();
    let manifest = runner_dir.join("Cargo.toml");
    std::fs::write(&manifest, "").unwrap();
    let built = dir.join(RUNNER_BIN);
    std::fs::write(&built, "fresh").unwrap();

    let env_log = dir.join("cargo-env.txt");
    let script = dir.join("env-recording-cargo");
    let messages = artifact_message(&manifest, &built);
    std::fs::write(
        &script,
        format!(
            "#!/bin/sh\n\
             printf 'SHA=%s\\nROOT=%s\\n' \"${{POOT_BUILD_SHA-<unset>}}\" \"${{POOT_CHECKOUT_ROOT-<unset>}}\" > \"{}\"\n\
             cat <<'JSON'\n{messages}\nJSON\n",
            env_log.display()
        ),
    )
    .unwrap();
    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();

    // Even when `POOT_CHECKOUT_ROOT` is set in the current process (Cargo's `.cargo/config.toml` sets it
    // for `cargo test`), the spawned cargo command receives neither variable.
    let got = build_runner_artifact_for_mode(script.to_str().unwrap(), &runner_dir, false).unwrap();
    assert_eq!(got, built);
    let logged = std::fs::read_to_string(&env_log).unwrap();
    assert_eq!(logged, "SHA=<unset>\nROOT=<unset>\n");

    std::fs::remove_dir_all(&dir).unwrap();
}

/// `verify_runner_build_sha` refuses stale, dirty-on-clean-ref, and malformed `--version` reports before
/// a runner binary can be uploaded to a pod.
#[test]
fn verify_runner_build_sha_checks_embedded_commit_and_dirty_policy() {
    use std::os::unix::fs::PermissionsExt;

    let dir = unique_temp_dir("runner-verify-sha");
    let expected = "a".repeat(40);
    let stale = "b".repeat(40);

    let make_bin = |name: &str, output: &str| {
        let p = dir.join(name);
        std::fs::write(&p, format!("#!/bin/sh\nprintf '%s\\n' '{output}'\n")).unwrap();
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755)).unwrap();
        p
    };

    let exact_bin = make_bin("exact", &format!("{RUNNER_BIN} {expected}"));
    assert_eq!(
        verify_runner_build_sha(&exact_bin, &expected, false).unwrap(),
        expected
    );

    let dirty_bin = make_bin("dirty", &format!("{RUNNER_BIN} {expected}-dirty"));
    assert_eq!(
        verify_runner_build_sha(&dirty_bin, &expected, true).unwrap(),
        format!("{expected}-dirty")
    );
    let dirty_err = verify_runner_build_sha(&dirty_bin, &expected, false).unwrap_err();
    assert!(
        matches!(
            dirty_err.downcast_ref::<RunnerBuildShaError>(),
            Some(RunnerBuildShaError::DirtyBuildSha { .. })
        ),
        "{dirty_err:#}"
    );
    assert!(
        format!("{dirty_err:#}").contains("dirty build_sha"),
        "{dirty_err:#}"
    );

    let stale_bin = make_bin("stale", &format!("{RUNNER_BIN} {stale}"));
    let stale_err = verify_runner_build_sha(&stale_bin, &expected, true).unwrap_err();
    assert!(
        matches!(
            stale_err.downcast_ref::<RunnerBuildShaError>(),
            Some(RunnerBuildShaError::StaleBuildSha { .. })
        ),
        "{stale_err:#}"
    );
    assert!(
        format!("{stale_err:#}").contains("stale build_sha"),
        "{stale_err:#}"
    );

    let malformed_bin = make_bin("malformed", &format!("{RUNNER_BIN} not-a-sha"));
    let malformed_err = verify_runner_build_sha(&malformed_bin, &expected, true).unwrap_err();
    assert!(
        matches!(
            malformed_err.downcast_ref::<RunnerBuildShaError>(),
            Some(RunnerBuildShaError::MalformedBuildSha { .. })
        ),
        "{malformed_err:#}"
    );
    assert!(
        format!("{malformed_err:#}").contains("malformed build_sha"),
        "{malformed_err:#}"
    );

    let bad_bin = make_bin("bad", "something-else 1234");
    let bad_err = verify_runner_build_sha(&bad_bin, &expected, true).unwrap_err();
    assert!(
        matches!(
            bad_err.downcast_ref::<RunnerBuildShaError>(),
            Some(RunnerBuildShaError::UnexpectedVersionOutput { .. })
        ),
        "{bad_err:#}"
    );
    assert!(format!("{bad_err:#}").contains("unexpected"), "{bad_err:#}");

    std::fs::remove_dir_all(&dir).unwrap();
}

/// SC-001: `run` pins its image tag to a digest before any run row or pod exists; the run records the digest
/// reference, the pods are created from it, and the sweep command exports its digest, so the `env.json` the
/// sweep writes names the image that ran. Mutation: `pin_run_image` returns `a` unpinned, or the sweep
/// command drops `POOT_BENCH_IMAGE_DIGEST`, and this goes red. `sweep` refuses a run whose image is still a tag.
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

/// A new run records the repeats it was asked for.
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
    parse_manifest(GGUF_MANIFEST)
        .unwrap()
        .models
        .into_iter()
        .find(|m| m.id == id)
        .unwrap()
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

#[test]
fn halt_now_counts_a_pod_deleted_by_id_and_still_listed_once() {
    struct LaggingList<'a> {
        inner: &'a FakePods,
        stale_pod: RefCell<Option<Pod>>,
    }
    impl PodApi for LaggingList<'_> {
        fn list_pods(&self) -> Result<Vec<Pod>> {
            let mut pods = self.inner.list_pods()?;
            if let Some(pod) = self.stale_pod.borrow_mut().take() {
                pods.push(pod);
            }
            Ok(pods)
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
            // Wall time, like the production clock: `list_for_reap` takes its `listed_at` from this clock,
            // and the pod of `pod_known_past_the_grace` is known relative to `now_secs()`.
            crate::clock::Timestamp::from_secs(now_secs())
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

/// Write one gathered set of `name` under `results`, with the `env.json` that names its hardware.
fn set_with_env(results: &Path, name: &str, env: &str) {
    let dir = results.join(gather::canonical_dir(name, Some("NVIDIA GeForce RTX 3090")).unwrap());
    std::fs::create_dir_all(&dir).unwrap();
    for file in ["env.json", "results.jsonl", "report.md"] {
        std::fs::write(dir.join(file), env).unwrap();
    }
}

fn env_of(gpu_driver: &str, cpu: &str) -> String {
    format!(r#"{{"gpu_name":"NVIDIA GeForce RTX 3090","gpu_driver":"{gpu_driver}","cpu":"{cpu}"}}"#)
}

/// The extension's pod must have the sets' GPU, driver and CPU (design 5.4: repeats from another host CPU are
/// another population, so sets of two hosts are two cells).
#[test]
fn an_extension_on_the_same_hardware_is_allowed() {
    let results = unique_temp_dir("extend-same");
    let set = "run-1792632197-1";
    let models = vec![manifest_model("dense")];
    let env = env_of("580.95.05", "AMD EPYC 7663 56-Core Processor");
    set_with_env(&results, &format!("{set}-dense"), &env);
    set_with_env(&results, &format!("{set}-dense-r2"), &env);

    let host = super::run::extend_host(&results, set, &models)
        .unwrap()
        .expect("identical hardware extends");
    assert_eq!(host.cpu, "AMD EPYC 7663 56-Core Processor");
    assert_eq!(host.gpu_driver, "580.95.05");
}

/// The incident: five repeats on an EPYC 7663 host, the extension on an EPYC 7452 one. Red when the
/// set-to-set comparison is skipped.
#[test]
fn an_extension_on_another_host_cpu_is_refused_and_says_why() {
    let results = unique_temp_dir("extend-cpu");
    let set = "run-1792632197-2";
    let models = vec![manifest_model("dense")];
    set_with_env(
        &results,
        &format!("{set}-dense"),
        &env_of("580.95.05", "AMD EPYC 7663 56-Core Processor"),
    );
    set_with_env(
        &results,
        &format!("{set}-dense-r2"),
        &env_of("580.95.05", "AMD EPYC 7452 64-Core Processor"),
    );

    let error = super::run::extend_host(&results, set, &models).unwrap_err();
    let text = format!("{error:#}");
    assert!(text.contains("7663"), "{text}");
    assert!(text.contains("7452"), "{text}");
    assert!(text.contains("different cells"), "{text}");
}

/// A different driver is a different host too (the harness records what `nvidia-smi` reports).
#[test]
fn a_different_driver_is_refused_too() {
    let results = unique_temp_dir("extend-driver");
    let set = "run-1792632197-3";
    let models = vec![manifest_model("dense")];
    set_with_env(
        &results,
        &format!("{set}-dense"),
        &env_of("580.95.05", "AMD EPYC 7663 56-Core Processor"),
    );
    set_with_env(
        &results,
        &format!("{set}-dense-r2"),
        &env_of("570.1.2", "AMD EPYC 7663 56-Core Processor"),
    );

    let error = super::run::extend_host(&results, set, &models).unwrap_err();
    assert!(format!("{error:#}").contains("driver"), "{error:#}");
}

/// A set whose `env.json` does not say where it ran cannot be shown to match (design 5.4).
#[test]
fn a_set_that_does_not_name_its_hardware_cannot_be_extended() {
    let results = unique_temp_dir("extend-noenv");
    let set = "run-1792632197-4";
    let models = vec![manifest_model("dense")];
    set_with_env(
        &results,
        &format!("{set}-dense"),
        r#"{"gpu_name":"NVIDIA GeForce RTX 3090"}"#,
    );

    let error = super::run::extend_host(&results, set, &models).unwrap_err();
    assert!(
        format!("{error:#}").contains("cannot be compared"),
        "{error:#}"
    );
}

/// A request as the refusal gate sees it: exactly the dimensions `SameRequest` compares (R2-F3).
fn same_request(models: &[&str]) -> SameRequest {
    let mut models: Vec<String> = models.iter().map(|model| (*model).to_string()).collect();
    models.sort_unstable();
    models.dedup();
    SameRequest {
        models,
        repeats: 1,
        class_id: "class-a".to_string(),
        max_price_per_hour: Some(0.40),
        scenario: "decode-curve".to_string(),
        backend: None,
        framework: None,
        concurrency: None,
        git_ref: "HEAD=abc1234".to_string(),
        results_dir: "/work/poot/benchmarks/results".to_string(),
        models_root: "/root/models".to_string(),
        extend_set: None,
        sweep_timeout_s: 3600,
    }
}

/// One bench job of `plan` that asks for `request` apart from its model: its payload carries the request's
/// dimensions and its set id follows the same rule `cmd_run` writes (`<set>-<model>` for `--extend-set`).
fn run_job(id: &str, plan: &str, model: &str, request: &SameRequest, state: JobState) -> PoolJob {
    let payload = BenchJobPayload {
        model: model.to_string(),
        scenario: request.scenario.clone(),
        git_ref: request.git_ref.clone(),
        results_dir: request.results_dir.clone(),
        models_root: request.models_root.clone(),
        sweep_timeout_s: request.sweep_timeout_s,
        extend_set: request.extend_set.is_some(),
        ..BenchJobPayload::default()
    };
    let set_id = match &request.extend_set {
        Some(set) => format!("{set}-{model}"),
        None => format!("{plan}-{model}"),
    };
    PoolJob {
        id: id.to_string(),
        plan_id: plan.to_string(),
        kind: JobKind::Bench,
        class_id: request.class_id.clone(),
        state,
        budget_usd: 5.0,
        max_burn_usd_per_hour: 2.0,
        max_price_per_hour: request.max_price_per_hour,
        est_s: 600,
        budget_s: 900,
        give_up_at: None,
        payload_json: serde_json::to_string(&payload).unwrap(),
        pod_id: None,
        lease_token: None,
        exit_code: None,
        reason: None,
        created_at: 100,
        updated_at: 100,
        started_at: None,
        ended_at: None,
        model: Some(model.to_string()),
        set_id: Some(set_id),
        host_identity: None,
        repeats: request.repeats,
        repeats_gathered: 0,
        attempts_charged: 0,
        retry_after: None,
    }
}

/// Insert a `run-*` plan whose job per model ends in the state given beside it.
fn insert_plan(db: &Db, plan: &str, cells: &[(&str, JobState)], request: &SameRequest) {
    for (n, (model, state)) in cells.iter().enumerate() {
        db.insert_job(&run_job(
            &format!("{plan}-{n}"),
            plan,
            model,
            request,
            *state,
        ))
        .unwrap();
    }
}

/// R3-F1: the refusal is checked **before the runner is built** - a refused `run` costs no release build and
/// no scratch worktree. Nothing drives `cmd_run` end to end (it needs the registry for the image pin), so the
/// placement is pinned where it lives: in `cmd_run`, the image pin must come first (the class id is part of
/// the request), the refusal before `Scratch::new`/`build_poot_runner`. Deleting or moving the call after the
/// build makes this red.
#[test]
fn the_refusal_is_checked_before_the_runner_is_built() {
    // Read the source the way this crate reads files in tests: from the checkout the run is in, never from a
    // path baked in at compile time (POOT-1354, `no_baked_checkout_paths`).
    let source = std::fs::read_to_string(
        crate::workflow::repo_root()
            .expect("the checkout the test runs in")
            .join("crates/poot-orchestrator/src/workflow/run.rs"),
    )
    .expect("read run.rs");
    let cmd_run = &source[source
        .find("pub(crate) fn cmd_run")
        .expect("cmd_run is in run.rs")..];
    let pin = cmd_run
        .find("pin_run_image(")
        .expect("cmd_run pins the image before it builds");
    let refusal = cmd_run
        .find("unfinished_plan_refusal(&db")
        .expect("cmd_run asks for the refusal");
    let scratch = cmd_run
        .find("Scratch::new(\"run\")")
        .expect("cmd_run creates its scratch for the build");
    let build = cmd_run
        .find("build_poot_runner(")
        .expect("cmd_run builds the runner");
    assert!(
        pin < refusal,
        "the request must be comparable (class id, recorded ref) before the refusal: pin {pin} !< refusal {refusal}"
    );
    assert!(
        refusal < scratch,
        "a refused run must not even create the build's scratch worktree: refusal {refusal} !< scratch {scratch}"
    );
    assert!(
        refusal < build,
        "a refused run must not reach the build (R3-F1): refusal {refusal} !< build {build}"
    );
}

/// R2-F1/R2-F2: the refusal matches a plan against **all** of its jobs, terminal ones included, and only the
/// non-terminal subset decides "unfinished" and is named in the message. A plan of a subset of the request's
/// cells is a duplicate too: its overlapping cell would be bought twice.
/// Mutation (R2-F1, red before the fix): build the plan's model set from `db.active_jobs()` only and the
/// partially terminal plan is not matched at all.
#[test]
fn an_unfinished_plan_of_the_same_request_is_refused() {
    // Control: every job of the plan is still active.
    let db = Db::open(":memory:").unwrap();
    let request = same_request(&["a", "b", "c"]);
    insert_plan(
        &db,
        "run-1",
        &[
            ("a", JobState::Running),
            ("b", JobState::Queued),
            ("c", JobState::Setup),
        ],
        &request,
    );
    let found = unfinished_same_request(&db, &request).unwrap().unwrap();
    assert_eq!(found.plan_id, "run-1");
    assert_eq!(found.active.len(), 3);
    assert_eq!(found.total_jobs, 3);
    assert_eq!(found.overlap, ["a", "b", "c"]);

    // The case this rule exists for: a hard kill left one job `done` and two still working.
    let db = Db::open(":memory:").unwrap();
    insert_plan(
        &db,
        "run-2",
        &[
            ("a", JobState::Done),
            ("b", JobState::Running),
            ("c", JobState::Queued),
        ],
        &request,
    );
    let found = unfinished_same_request(&db, &request).unwrap().unwrap();
    assert_eq!(
        found.plan_id, "run-2",
        "a terminal job must not hide the plan"
    );
    assert_eq!(found.total_jobs, 3, "the whole plan is counted");
    assert_eq!(
        found
            .active
            .iter()
            .map(|job| job.id.as_str())
            .collect::<Vec<_>>(),
        ["run-2-1", "run-2-2"],
        "only the non-terminal jobs are what the scheduler is still working on"
    );
    assert_eq!(found.overlap, ["a", "b", "c"]);

    // A request that is a subset of an unfinished plan still duplicates its cells.
    let db = Db::open(":memory:").unwrap();
    insert_plan(
        &db,
        "run-3",
        &[
            ("a", JobState::Running),
            ("b", JobState::Running),
            ("c", JobState::Running),
        ],
        &request,
    );
    let subset = same_request(&["a"]);
    let found = unfinished_same_request(&db, &subset).unwrap().unwrap();
    assert_eq!(found.plan_id, "run-3");
    assert_eq!(found.overlap, ["a"]);

    // And a request whose cells all sit in a partially finished plan is refused with a message that says so.
    let refusal = unfinished_plan_refusal(&db, &subset, false, false)
        .unwrap()
        .expect("the subset must be refused");
    assert!(refusal.contains("run-3"), "{refusal}");
    assert!(refusal.contains("not terminal"), "{refusal}");
    assert!(refusal.contains("--allow-unfinished-plan"), "{refusal}");
}

/// R2-F2: a plan that has ended is not a duplicate of anything, and neither is a plan of other cells.
#[test]
fn a_finished_plan_or_a_plan_of_other_cells_is_not_refused() {
    let request = same_request(&["a", "b"]);

    let db = Db::open(":memory:").unwrap();
    insert_plan(
        &db,
        "run-done",
        &[("a", JobState::Done), ("b", JobState::Failed)],
        &request,
    );
    assert!(
        unfinished_same_request(&db, &request).unwrap().is_none(),
        "every job terminal: the plan is over, running again is a new run"
    );
    assert!(
        unfinished_plan_refusal(&db, &request, false, false)
            .unwrap()
            .is_none()
    );

    let db = Db::open(":memory:").unwrap();
    insert_plan(
        &db,
        "run-other",
        &[("x", JobState::Running), ("y", JobState::Running)],
        &request,
    );
    assert!(
        unfinished_same_request(&db, &same_request(&["z"]))
            .unwrap()
            .is_none(),
        "disjoint cells: nothing would be bought twice"
    );
}

/// R2-F2/R2-F3: every compared dimension separates this request from an unfinished plan of another one, so
/// only a genuinely identical request is refused.
#[test]
fn a_different_request_on_any_compared_dimension_is_not_refused() {
    let db = Db::open(":memory:").unwrap();
    let request = same_request(&["a", "b"]);
    insert_plan(
        &db,
        "run-1",
        &[("a", JobState::Running), ("b", JobState::Running)],
        &request,
    );

    let mut other_models = same_request(&["a", "c"]);
    other_models.models = vec!["z".to_string()];
    let mut other_repeats = same_request(&["a", "b"]);
    other_repeats.repeats = 2;
    let mut other_class = same_request(&["a", "b"]);
    other_class.class_id = "class-b".to_string();
    let mut other_price = same_request(&["a", "b"]);
    other_price.max_price_per_hour = Some(0.50);
    let mut other_scenario = same_request(&["a", "b"]);
    other_scenario.scenario = "decode-curve-v2".to_string();
    let mut other_ref = same_request(&["a", "b"]);
    other_ref.git_ref = "v0.3.0=deadbee".to_string();
    let mut other_results = same_request(&["a", "b"]);
    other_results.results_dir = "/elsewhere/results".to_string();
    let mut other_models_root = same_request(&["a", "b"]);
    other_models_root.models_root = "/workspace/models".to_string();
    let mut extending = same_request(&["a", "b"]);
    extending.extend_set = Some("run-1792632197-3202502".to_string());
    let mut other_timeout = same_request(&["a", "b"]);
    other_timeout.sweep_timeout_s = 7200;

    for (what, candidate) in [
        ("models", other_models),
        ("repeats", other_repeats),
        ("class", other_class),
        ("price cap", other_price),
        ("scenario", other_scenario),
        ("ref under test", other_ref),
        ("results root", other_results),
        ("model root", other_models_root),
        ("extend-set", extending),
        ("sweep timeout", other_timeout),
    ] {
        assert!(
            unfinished_same_request(&db, &candidate).unwrap().is_none(),
            "{what} differs: not the same request"
        );
    }
}

/// R2-F2: the two flags that opt out of the rule are never refused (the dry run rents nothing; the other is
/// the operator's checked decision after reading `status`).
#[test]
fn dry_run_and_allow_unfinished_plan_are_never_refused() {
    let db = Db::open(":memory:").unwrap();
    let request = same_request(&["a"]);
    insert_plan(&db, "run-1", &[("a", JobState::Running)], &request);

    assert!(
        unfinished_plan_refusal(&db, &request, false, false)
            .unwrap()
            .is_some(),
        "the default must refuse"
    );
    assert!(
        unfinished_plan_refusal(&db, &request, true, false)
            .unwrap()
            .is_none(),
        "--dry-run rents nothing, so it is never refused"
    );
    assert!(
        unfinished_plan_refusal(&db, &request, false, true)
            .unwrap()
            .is_none(),
        "--allow-unfinished-plan is the operator's opt-in"
    );
    assert!(
        unfinished_plan_refusal(&db, &request, true, true)
            .unwrap()
            .is_none()
    );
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
            assert_ne!(
                pod_status(self.db, "unseen-pod"),
                "terminated",
                "halt_pass must not reconcile pods while ledger is unreadable"
            );
            self.db.break_ledger_reads(false);
        }
    }

    let db = Db::open(":memory:").unwrap();
    register_rtx3090_class(&db);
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
            min_cuda_version: None,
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
        db.reap_protection().unwrap().pod_ids.is_empty(),
        "the pod was never recorded"
    );

    let targets = reap_targets(&pods, &owner, &db.reap_protection().unwrap(), false);
    assert_eq!(targets, vec![pods[0].id.clone()]);

    assert_eq!(reap(&db, &cloud, false).unwrap(), 1);
    assert!(cloud.ids().is_empty(), "reap deleted the unrecorded pod");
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
fn plan_file_unfinished_refusal_blocks_active_multi_class_plan_unless_opted_out() {
    let db = Db::open(":memory:").unwrap();
    let req_a = SameRequest {
        models: vec!["qwen3-0.6b".to_string()],
        repeats: 5,
        class_id: "rtx3090".to_string(),
        max_price_per_hour: Some(0.5),
        scenario: "decode-curve".to_string(),
        backend: None,
        framework: None,
        concurrency: None,
        git_ref: "HEAD=deadbee".to_string(),
        results_dir: "/tmp/results".to_string(),
        models_root: "/workspace/models".to_string(),
        extend_set: None,
        sweep_timeout_s: 3600,
    };
    let mut req_b = req_a.clone();
    req_b.class_id = "a100-sxm".to_string();
    req_b.max_price_per_hour = Some(1.5);
    req_b.models = vec!["qwen3-4b".to_string()];

    db.insert_job(&run_job(
        "run-100-0",
        "run-100",
        "qwen3-0.6b",
        &req_a,
        JobState::Done,
    ))
    .unwrap();
    db.insert_job(&run_job(
        "run-100-1",
        "run-100",
        "qwen3-4b",
        &req_b,
        JobState::Running,
    ))
    .unwrap();

    let plan = PlanFile {
        schema_version: 1,
        manifest: "benchmarks/manifest.toml".to_string(),
        manifest_sha256: "0".repeat(64),
        results_dir: None,
        repeats: 5,
        total_required_cells: 2,
        verified_cells: 0,
        missing_cells: 2,
        unverified_cells: 0,
        total_hours: 1.0,
        total_est_usd: 1.0,
        recommended_budget_usd: 2.0,
        gpu_classes: vec![
            ManifestGpuClass {
                id: "rtx3090".to_string(),
                gpu_types: vec!["NVIDIA GeForce RTX 3090".to_string()],
                clouds: vec!["SECURE".to_string()],
                image: "ghcr.io/kikijiki/poot-bench:latest".to_string(),
                container_disk_gb: 120,
                gpu_count: 1,
                min_cuda: None,
                max_price_per_hour: 0.5,
                idle_ttl_min: 15,
                max_age_h: 12,
                boot_deadline_min: None,
                data_centers: vec![],
            },
            ManifestGpuClass {
                id: "a100-sxm".to_string(),
                gpu_types: vec!["NVIDIA A100-SXM4-80GB".to_string()],
                clouds: vec!["SECURE".to_string()],
                image: "ghcr.io/kikijiki/poot-bench:latest".to_string(),
                container_disk_gb: 120,
                gpu_count: 1,
                min_cuda: None,
                max_price_per_hour: 1.5,
                idle_ttl_min: 15,
                max_age_h: 12,
                boot_deadline_min: None,
                data_centers: vec![],
            },
        ],
        classes: vec![],
        jobs: vec![
            PlannedJob {
                id: "job-0".to_string(),
                class_id: "rtx3090".to_string(),
                model: "qwen3-0.6b".to_string(),
                scenario: "decode-curve".to_string(),
                repeats: 5,
                per_repeat_est_s: 60,
                est_s: 300,
                budget_s: 900,
                est_usd: 0.1,
                cells: vec![],
            },
            PlannedJob {
                id: "job-1".to_string(),
                class_id: "a100-sxm".to_string(),
                model: "qwen3-4b".to_string(),
                scenario: "decode-curve".to_string(),
                repeats: 5,
                per_repeat_est_s: 120,
                est_s: 600,
                budget_s: 1800,
                est_usd: 0.3,
                cells: vec![],
            },
        ],
    };

    let ctx = PlanRefusalContext {
        recorded_git_ref: "HEAD=deadbee",
        results_dir: Path::new("/tmp/results"),
        models_root: "/workspace/models",
        sweep_timeout_s: 3600,
    };
    let refusal = plan_file_unfinished_refusal(&db, &plan, &ctx, false, false)
        .unwrap()
        .expect("unfinished multi-class plan must be refused");
    assert!(refusal.contains("run-100"), "{refusal}");
    assert!(
        plan_file_unfinished_refusal(&db, &plan, &ctx, true, false)
            .unwrap()
            .is_none(),
        "--dry-run must bypass the unfinished-plan refusal"
    );
    assert!(
        plan_file_unfinished_refusal(&db, &plan, &ctx, false, true)
            .unwrap()
            .is_none(),
        "--allow-unfinished-plan must bypass the unfinished-plan refusal"
    );
}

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
