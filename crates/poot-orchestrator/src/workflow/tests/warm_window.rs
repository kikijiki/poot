//! The end of a keep-warm window (POOT-1708): the pod is deleted with no further `exec` and no session, by the
//! pod's own timer and by this machine's `reconcile` pass.

use super::*;
use crate::db::HaltKind;

/// The arguments that create a pod, with a CUDA floor of their own: without one the floor is read from the
/// image's registry.
const CREATE: [&str; 4] = ["--cmd", "true", "--min-cuda-version", "12.0"];

/// `exec` `run_id` on a pod it creates the way the guard does, so the spend ledger holds the create.
fn created_exec(db: &Db, cloud: &FakePods, run_id: &str) -> ExecPod {
    cloud.secure_cost.set(Some(1.0));
    acquire_exec_pod(
        db,
        &Recorded { pods: cloud, db },
        &MockRegistry::resolving_to(DIGEST),
        &exec_args_with(&CREATE),
        run_id,
        &no_warm_probe(),
        &HashMap::new(),
        Duration::ZERO,
    )
    .unwrap()
}

/// One created pod, kept warm until `minutes` from now (negative: the window has ended).
fn warm_pod(minutes: i64) -> (Db, FakePods, String) {
    let db = Db::open(":memory:").unwrap();
    let cloud = FakePods::default();
    let pod = created_exec(&db, &cloud, "exec-1");
    db.set_warm("exec-1", &iso_in_minutes(minutes)).unwrap();
    (db, cloud, pod.pod_id)
}

fn run_status(db: &Db, run_id: &str) -> String {
    db.run_status(run_id).unwrap().unwrap()
}

fn live_in_ledger(db: &Db) -> Vec<String> {
    db.spend_live_pods()
        .unwrap()
        .into_iter()
        .map(|pod| pod.pod_id)
        .collect()
}

/// `exec_on_pod` of `args` on a created pod, with `remote` as the pod's shell.
fn run_exec(db: &Db, cloud: &FakePods, remote: &LocalPod, args: &[&str]) -> (ExecEnd, String) {
    let pod = created_exec(db, cloud, "exec-1");
    let logpath = unique_temp_dir("log").join("exec-1.log");
    let end = exec_on_pod(
        db,
        cloud,
        remote,
        &exec_args_with(args),
        "exec-1",
        &logpath,
        &pod,
    );
    (end, pod.pod_id)
}

/// What a `reconcile` pass at `now` (unix seconds) deletes of the kept-warm pods.
fn deleted_at(db: &Db, cloud: &FakePods, now: i64) -> Vec<String> {
    delete_expired_warm_pods(db, now, |id| delete_pod_confirmed(cloud, id)).unwrap()
}

/// The unix timestamp written to `/run/poot/deadline` by `command`.
fn written_deadline(command: &str) -> i64 {
    parse_written_deadline(command).unwrap_or_else(|| panic!("not a deadline write: {command}"))
}

/// POOT-1708 (acceptance): a warm window that ends with no further `exec` ends with the pod deleted by the next
/// pass of `reconcile`, which a timer runs with no session; a pass inside the window leaves it. Mutation: take the
/// `delete_expired_warm_pods` call out of `reconcile` (the DB-only pass it was) and nothing is deleted.
#[test]
fn a_warm_window_that_ends_with_no_further_exec_ends_with_the_pod_deleted() {
    let (db, cloud, pod_id) = warm_pod(20);
    reconcile(&db, &cloud).unwrap();
    assert!(cloud.deleted.borrow().is_empty(), "inside the window");

    db.set_warm("exec-1", &iso_in_minutes(-1)).unwrap();
    let report = reconcile(&db, &cloud).unwrap();

    assert_eq!(*cloud.deleted.borrow(), [pod_id.as_str()]);
    assert_eq!(report.warm_pods_deleted, [pod_id.as_str()]);
    assert_eq!(run_status(&db, "exec-1"), "aborted");
    assert_eq!(pod_status(&db, &pod_id), "terminated");
    assert!(live_in_ledger(&db).is_empty(), "the ledger stops accruing");
    assert!(
        db.spend_halt().unwrap().is_none(),
        "a delete that succeeded halts nothing"
    );
}

/// An `exec --keep-warm` moves the pod's own removal to the grace after the window, records the window the next
/// `reconcile` pass ends, and says both in its last line. Mutations: drop the `arm_pod_ttl` call of
/// `keep_pod_warm` and the last timer armed is the 60-minute one of the start; record the window as ending with the
/// pod's removal and the pass after 20 minutes deletes nothing.
#[test]
fn an_exec_that_keeps_its_pod_warm_ends_it_with_its_window() {
    let db = Db::open(":memory:").unwrap();
    let cloud = FakePods::default();
    let remote = LocalPod::new(0);
    let before = now_secs();

    let (end, pod_id) = run_exec(
        &db,
        &cloud,
        &remote,
        &["--cmd", "true", "--max-cmd", "10m", "--keep-warm", "20"],
    );
    let after = now_secs();
    end.result.unwrap();

    let commands = remote.commands();
    let last = commands.last().expect("last command updates deadline");
    let moved = written_deadline(last);
    let want_secs = (20 * 60) + WARM_REMOVAL_GRACE.as_secs() as i64;
    assert!(
        (before + want_secs..=after + want_secs).contains(&moved),
        "moved={moved}, expected in [{}, {}] ({commands:?})",
        before + want_secs,
        after + want_secs
    );
    assert_eq!(
        *last,
        crate::shell::write_deadline_command(Timestamp::from_secs(moved))
    );
    assert!(cloud.deleted.borrow().is_empty(), "kept");
    let line = end.pod_left.expect("a kept pod says what removes it");
    for part in [
        "is kept warm until ",
        "(20 min)",
        "`poot-orchestrator reconcile`",
        "the pod's own timer removes it at ",
    ] {
        assert!(line.contains(part), "missing {part:?}: {line}");
    }
    assert!(deleted_at(&db, &cloud, before + 20 * 60 - 1).is_empty());
    assert_eq!(deleted_at(&db, &cloud, after + 20 * 60), [pod_id]);
}

/// A window never moves the pod past the lifetime armed at the start, which `--pod-ttl` and the plan's budget
/// bound: the window is cut to end the grace before it. Mutation: drop `.min(left)` in `keep_pod_warm` and the
/// pod's timer is moved to 65 minutes.
#[test]
fn a_warm_window_never_moves_the_pod_past_its_lifetime() {
    let db = Db::open(":memory:").unwrap();
    let cloud = FakePods::default();
    let remote = LocalPod::new(0);
    let before = now_secs();

    let (end, pod_id) = run_exec(
        &db,
        &cloud,
        &remote,
        &["--cmd", "true", "--keep-warm", "60", "--pod-ttl", "30"],
    );
    let after = now_secs();
    end.result.unwrap();

    let moved = written_deadline(remote.commands().last().unwrap());
    assert!(
        (before + 30 * 60 - 60..=after + 30 * 60).contains(&moved),
        "moved={moved}, before={before}, after={after}"
    );
    assert!(deleted_at(&db, &cloud, before + 24 * 60 - 1).is_empty());
    assert_eq!(deleted_at(&db, &cloud, after + 25 * 60), [pod_id]);
}

/// A lifetime with no room for a window keeps nothing: the pod is torn down and the exec says its request failed.
/// Mutation: drop the zero-window check in `keep_pod_warm` and the exec succeeds with a window already over.
#[test]
fn a_lifetime_too_short_for_a_warm_window_tears_the_pod_down() {
    let db = Db::open(":memory:").unwrap();
    let cloud = FakePods::default();

    let (end, pod_id) = run_exec(
        &db,
        &cloud,
        &LocalPod::new(0),
        &["--cmd", "true", "--keep-warm", "10", "--pod-ttl", "4"],
    );

    let err = format!("{:#}", end.result.unwrap_err());
    assert!(err.contains("could not be kept warm"), "{err}");
    assert!(err.contains("--pod-ttl"), "{err}");
    assert_eq!(*cloud.deleted.borrow(), [pod_id]);
    assert_eq!(run_status(&db, "exec-1"), "done");
    assert_eq!(end.pod_left, None);
}

/// A pod whose own removal cannot be moved to the window is not kept on its longer lifetime: it is torn down at
/// once. Mutation: ignore the error of `arm_pod_ttl` in `keep_pod_warm` and the pod is kept.
#[test]
fn a_pod_whose_timer_cannot_be_moved_to_its_window_is_torn_down() {
    let db = Db::open(":memory:").unwrap();
    let cloud = FakePods::default();

    let (end, pod_id) = run_exec(
        &db,
        &cloud,
        &LocalPod::arming_only_once(),
        &["--cmd", "true", "--keep-warm", "20"],
    );

    let err = format!("{:#}", end.result.unwrap_err());
    assert!(err.contains("could not be kept warm"), "{err}");
    assert!(err.contains("remote pod deadline failed"), "{err}");
    assert_eq!(*cloud.deleted.borrow(), [pod_id]);
    assert_eq!(run_status(&db, "exec-1"), "done");
}

/// When that teardown fails too, the pod is left with a window that has ended, so the next `reconcile` pass tries
/// the delete again. Mutation: drop the `set_warm` after the failed teardown and the pass deletes nothing.
#[test]
fn a_pod_that_could_not_be_kept_or_deleted_is_deleted_by_the_next_pass() {
    let db = Db::open(":memory:").unwrap();
    let cloud = FakePods::refusing_deletes();

    let (end, pod_id) = run_exec(
        &db,
        &cloud,
        &LocalPod::arming_only_once(),
        &["--cmd", "true", "--keep-warm", "20"],
    );
    let err = format!("{:#}", end.result.unwrap_err());
    assert!(
        err.contains("was not deleted and may still be billing"),
        "{err}"
    );

    cloud.refuse_delete.set(false);
    reconcile(&db, &cloud).unwrap();

    assert_eq!(*cloud.deleted.borrow(), [pod_id]);
}

/// `--keep` says what removes its pod too. Mutation: leave `pod_left` unset in the `--keep` arm.
#[test]
fn a_pod_left_by_keep_says_what_removes_it() {
    let db = Db::open(":memory:").unwrap();
    let cloud = FakePods::default();

    let (end, _) = run_exec(&db, &cloud, &LocalPod::new(0), &["--cmd", "true", "--keep"]);

    end.result.unwrap();
    let line = end.pod_left.expect("a kept pod says what removes it");
    assert!(line.contains("its own timer removes it at "), "{line}");
}

/// A delete that fails latches the spend halt, names the pod, and is tried again by the next pass; the pass still
/// records other pods gone, and a later success does not lift the halt. Mutations: drop the `latch_teardown_halt`
/// call and no halt is latched; close the row before the delete and the second pass deletes nothing.
#[test]
fn a_warm_pod_that_cannot_be_deleted_latches_the_halt_and_is_tried_again() {
    let (db, cloud, pod_id) = warm_pod(-1);
    aged_pod(&db, "elsewhere", "busy");
    cloud.refuse_delete.set(true);

    let err = format!("{:#}", reconcile(&db, &cloud).unwrap_err());

    assert!(err.contains(&pod_id), "{err}");
    assert!(err.contains("the spend halt is latched"), "{err}");
    let halt = db.spend_halt().unwrap().expect("a halt is latched");
    assert_eq!(halt.kind, HaltKind::Teardown);
    assert!(halt.reason.contains(&pod_id), "{}", halt.reason);
    assert_eq!(run_status(&db, "exec-1"), "warm");
    assert_eq!(live_in_ledger(&db), [pod_id.as_str()]);
    assert_eq!(pod_status(&db, "elsewhere"), "terminated");

    cloud.refuse_delete.set(false);
    reconcile(&db, &cloud).unwrap();

    assert_eq!(*cloud.deleted.borrow(), [pod_id]);
    assert!(
        db.spend_halt().unwrap().is_some(),
        "only the owner clears a halt"
    );
}

/// Without a RunPod client (no key after a reboot) an expired warm pod cannot be deleted, which latches the halt;
/// with every window still running nothing is latched. Mutation: return the client error from `cmd_reconcile`
/// before looking at the windows and no halt is latched.
#[test]
fn a_reconcile_without_a_runpod_client_latches_the_halt_for_an_expired_window() {
    let (db, _cloud, pod_id) = warm_pod(20);
    let no_key = || -> Result<FakePods> { Err(anyhow!("RUNPOD_API_KEY is not set")) };
    cmd_reconcile(&db, no_key()).unwrap_err();
    assert!(db.spend_halt().unwrap().is_none(), "nothing was due");

    db.set_warm("exec-1", &iso_in_minutes(-1)).unwrap();
    cmd_reconcile(&db, no_key()).unwrap_err();

    let halt = db.spend_halt().unwrap().expect("a halt is latched");
    assert_eq!(halt.kind, HaltKind::Teardown);
    for part in [pod_id.as_str(), "RUNPOD_API_KEY is not set"] {
        assert!(halt.reason.contains(part), "{}", halt.reason);
    }
    assert_eq!(run_status(&db, "exec-1"), "warm");
}

/// The delete goes by id, so a pod list that fails does not keep an expired pod billing. Mutation: list before the
/// expired pods are deleted (`record_gone_pods(db, rp)?` first) and nothing is deleted.
#[test]
fn a_failed_list_does_not_keep_an_expired_warm_pod_billing() {
    let (db, cloud, pod_id) = warm_pod(-1);
    cloud.refuse_list.set(true);

    let err = format!("{:#}", reconcile(&db, &cloud).unwrap_err());

    assert!(err.contains("503"), "{err}");
    assert_eq!(*cloud.deleted.borrow(), [pod_id]);
    assert_eq!(run_status(&db, "exec-1"), "aborted");
}

/// Each expired row is closed by the delete of its pod, one that already removed itself included; a window still
/// running is kept. Mutation: drop the `warm_until <= ?1` filter of `expired_warm_execs` and the running window's
/// pod is deleted.
#[test]
fn a_pod_that_removed_itself_has_its_run_closed_and_a_running_window_is_kept() {
    let db = Db::open(":memory:").unwrap();
    let cloud = FakePods::default();
    let gone = created_exec(&db, &cloud, "exec-gone");
    let kept = created_exec(&db, &cloud, "exec-kept");
    db.set_warm("exec-gone", &iso_in_minutes(-5)).unwrap();
    db.set_warm("exec-kept", &iso_in_minutes(30)).unwrap();
    cloud.cloud.borrow_mut().retain(|pod| pod.0 != gone.pod_id);

    reconcile(&db, &cloud).unwrap();

    assert_eq!(run_status(&db, "exec-gone"), "aborted");
    assert_eq!(run_status(&db, "exec-kept"), "warm");
    assert_eq!(cloud.ids(), [kept.pod_id.as_str()]);
    assert_eq!(live_in_ledger(&db), [kept.pod_id]);
}

/// POOT-ADR-0121 Q9: the automatic pass deletes only a pod the spend ledger shows this database created. Another
/// warm row is closed, which leaves the pod to `reap`. Mutation: drop the `created_here` check and it is deleted.
#[test]
fn a_warm_pod_with_no_create_in_the_ledger_is_not_deleted_automatically() {
    let (db, cloud, _) = warm_pod_fixture(true);
    db.set_warm("exec-warm", &iso_in_minutes(-1)).unwrap();

    reconcile(&db, &cloud).unwrap();

    assert!(cloud.deleted.borrow().is_empty(), "{:?}", cloud.deleted);
    assert_eq!(run_status(&db, "exec-warm"), "aborted");
    assert!(db.spend_halt().unwrap().is_none());
}

/// `reap` deletes a pod past its window whoever kept it: nobody can adopt it, so an owner that cannot be proven
/// dead does not protect it. Mutation: take the `delete_expired_warm_pods` call out of `reap` and it is kept.
#[test]
fn reap_deletes_an_expired_warm_pod_whose_owner_cannot_be_proven_dead() {
    let (db, cloud, pod_id) = warm_pod(-1);
    db.set_exec_owner("exec-1", &foreign_owner(111)).unwrap();

    assert_eq!(reap(&db, &cloud, false).unwrap(), 1);

    assert_eq!(*cloud.deleted.borrow(), [pod_id]);
}

/// A `reap` whose delete of an expired pod fails latches the halt and leaves the row to its window: it is not
/// finalized as a dead owner's and swept up as an orphan, so the next pass still owns it. Mutation: let
/// `abort_stale_execs` finalize expired warm rows again and the orphan pass deletes the pod on a second try.
#[test]
fn a_reap_that_cannot_delete_an_expired_warm_pod_leaves_it_to_its_window() {
    let (db, cloud, pod_id) = warm_pod(-1);
    db.set_exec_owner("exec-1", &dead_owner()).unwrap();
    cloud.refuse_next_deletes.set(1);

    let err = format!("{:#}", reap(&db, &cloud, false).unwrap_err());

    assert!(err.contains(&pod_id), "{err}");
    assert_eq!(run_status(&db, "exec-1"), "warm");
    assert_eq!(cloud.ids(), [pod_id]);
    assert_eq!(
        db.spend_halt().unwrap().map(|halt| halt.kind),
        Some(HaltKind::Teardown)
    );
}

/// A window that ends while its pod is being probed is not adopted: after it the pod is the deleter's. The probe
/// sleeps until the window it started inside is over, and the window is far longer than what runs before the probe.
/// Mutation: drop the window check in `claim_pod` and the exec runs on the expired pod.
#[test]
fn a_window_that_ends_while_its_pod_is_probed_is_not_adopted() {
    let (db, cloud, _) = warm_pod_fixture(true);
    let until = now_secs() + 15;
    db.set_warm("exec-warm", &iso_from_secs(until)).unwrap();
    let probes = Cell::new(0);
    let slow = |_: &str, _: u16| {
        probes.set(probes.get() + 1);
        #[expect(
            clippy::disallowed_methods,
            reason = "legacy warm window expiry test waits on wall-clock second boundary"
        )]
        while now_secs() <= until {
            std::thread::sleep(Duration::from_millis(100));
        }
        true
    };

    let pod = acquire_exec_pod(
        &db,
        &cloud,
        &MockRegistry::resolving_to(DIGEST),
        &exec_args_with(&CREATE),
        "exec-1",
        &WarmProbe {
            reachable: &slow,
            pause: Duration::ZERO,
        },
        &HashMap::new(),
        Duration::ZERO,
    )
    .unwrap();

    assert_eq!(probes.get(), 1, "probed inside the window");
    assert_ne!(pod.pod_id, "pod-warm");
    assert_eq!(run_status(&db, "exec-warm"), "warm");
}

/// A pod kept warm for 20 minutes by `exec-1`, whose process has ended: what `run --reuse-pod` may name.
fn reusable_warm_pod(minutes: i64) -> (Db, FakePods, String) {
    let (db, cloud, pod_id) = warm_pod(minutes);
    db.set_exec_owner("exec-1", &dead_owner()).unwrap();
    (db, cloud, pod_id)
}

/// `run --reuse-pod pod_id` up to the point where it has its run and pod.
fn reuse_pod<P: PodCreate + ?Sized>(
    db: &Db,
    pods: &P,
    pod_id: &str,
) -> Result<(Run, Option<(String, u16)>)> {
    resolve_run(
        db,
        pods,
        &run_args(&["--reuse-pod", pod_id]),
        &named_models(&["m"]),
        "abc",
        Duration::ZERO,
    )
}

/// A second `exec` that adopts the warm pod, its ssh answering.
fn adopting_exec(db: &Db, cloud: &FakePods) -> ExecPod {
    acquire_exec_pod(
        db,
        cloud,
        &MockRegistry::resolving_to(DIGEST),
        &exec_args_with(&CREATE),
        "exec-2",
        &WarmProbe {
            reachable: &|_, _| true,
            pause: Duration::ZERO,
        },
        &HashMap::new(),
        Duration::ZERO,
    )
    .unwrap()
}

/// A provider on which something else happens while a pod is being read.
pub(super) struct DuringRead<'a, P = FakePods> {
    pub(super) pods: &'a P,
    pub(super) happens: &'a dyn Fn(),
}

impl<P: PodApi> PodApi for DuringRead<'_, P> {
    fn get_pod(&self, id: &str) -> Result<Pod> {
        (self.happens)();
        self.pods.get_pod(id)
    }
    fn list_pods(&self) -> Result<Vec<Pod>> {
        self.pods.list_pods()
    }
    fn gpu_catalog(&self) -> Result<GpuCatalog> {
        self.pods.gpu_catalog()
    }
    fn delete_pod(&self, id: &str) -> Result<()> {
        self.pods.delete_pod(id)
    }
}

impl<P: PodCreate> PodCreate for DuringRead<'_, P> {
    fn create_pod(&self, _spec: &CreateSpec<'_>) -> Result<Pod> {
        unimplemented!("the pod already exists")
    }
    fn tick(&self) -> Result<()> {
        unimplemented!("nothing waits")
    }
    fn intent_outcome(&self, _intent: i64) -> Result<IntentOutcome> {
        unimplemented!("the fake makes no create intents")
    }
    fn claim_admission(&self) -> ClaimAdmission<'_> {
        self.pods.claim_admission()
    }
}

/// `run --reuse-pod` on a kept-warm pod takes the warm claim: the exec's window then ends nothing, no later `exec`
/// adopts the pod under the sweep, and the pod's record names the run. Mutations: attach the run with `set_pod`
/// instead of `claim_pod` and the pass after the window deletes the pod under the running sweep; drop the update of
/// the pod record in `claim_pod` and it still names the exec.
#[test]
fn a_pod_a_sweep_reuses_is_not_deleted_when_the_execs_window_ends() {
    let (db, cloud, pod_id) = reusable_warm_pod(20);

    let (run, endpoint) = reuse_pod(&db, &cloud, &pod_id).unwrap();
    assert!(endpoint.is_some());
    db.set_status(&run.id, "sweeping").unwrap();

    assert_eq!(deleted_at(&db, &cloud, now_secs() + 21 * 60), [""; 0]);
    assert_eq!(run_status(&db, &run.id), "sweeping");
    assert_eq!(run_status(&db, "exec-1"), "done");
    assert_eq!(live_in_ledger(&db), [pod_id.as_str()]);
    let image = format!("ghcr.io/kikijiki/poot-bench@{DIGEST}");
    assert!(db.find_warm_execs(&image).unwrap().is_empty());
    let record = db.pod_record(&pod_id).unwrap().unwrap();
    assert_eq!(record.current_run, Some(run.id));
}

/// A window that has ended, also while `run` was reading the pod, refuses the reuse and leaves the pod to the
/// deleter. Mutation: drop the window check in `claim_pod` and the run takes the pod.
#[test]
fn a_pod_whose_window_ends_while_run_reads_it_is_not_reused() {
    let (db, cloud, pod_id) = reusable_warm_pod(20);
    let ends = || db.set_warm("exec-1", &iso_in_minutes(-1)).unwrap();
    let reading = DuringRead {
        pods: &cloud,
        happens: &ends,
    };

    let err = reuse_pod(&db, &reading, &pod_id).unwrap_err();

    assert!(err.downcast_ref::<Unrecoverable>().is_some(), "{err:#}");
    assert!(format!("{err:#}").contains("window"), "{err:#}");
    assert_eq!(run_status(&db, "exec-1"), "warm");
    assert_eq!(deleted_at(&db, &cloud, now_secs()), [pod_id]);
}

/// An `exec` that adopted the pod holds it: `run --reuse-pod` is refused although the exec that first created the
/// pod has ended. Mutation: drop the holder check in `claim_pod` and the reuse is accepted.
#[test]
fn a_pod_a_running_exec_adopted_cannot_be_reused() {
    let (db, cloud, pod_id) = reusable_warm_pod(20);
    assert_eq!(adopting_exec(&db, &cloud).pod_id, pod_id);

    let err = reuse_pod(&db, &cloud, &pod_id).unwrap_err();

    assert!(err.downcast_ref::<Unrecoverable>().is_some(), "{err:#}");
    assert!(format!("{err:#}").contains("exec-2"), "{err:#}");
}

/// The same when the adoption happens after `run` looked at the record, while it reads the pod: the claim looks
/// again in its own transaction. Mutation: drop the holder check in `claim_pod` and both run on the pod.
#[test]
fn a_pod_an_exec_adopts_while_run_reads_it_is_not_reused() {
    let (db, cloud, pod_id) = reusable_warm_pod(20);
    let adopts = || assert_eq!(adopting_exec(&db, &cloud).pod_id, pod_id);
    let reading = DuringRead {
        pods: &cloud,
        happens: &adopts,
    };

    let err = reuse_pod(&db, &reading, &pod_id).unwrap_err();

    assert!(err.downcast_ref::<Unrecoverable>().is_some(), "{err:#}");
    assert!(format!("{err:#}").contains("exec-2"), "{err:#}");
    assert_eq!(db.pod_id_for_run("exec-2").unwrap(), Some(pod_id));
}

/// A pod recorded gone while `run` was reading it is not reused. Mutation: drop the terminated check in
/// `claim_pod` and the run takes it, bringing its record back to life.
#[test]
fn a_pod_recorded_gone_while_run_reads_it_is_not_reused() {
    let (db, cloud, pod_id) = reusable_warm_pod(20);
    let goes = || db.pod_confirmed_deleted(&pod_id, now_secs()).unwrap();
    let reading = DuringRead {
        pods: &cloud,
        happens: &goes,
    };

    let err = reuse_pod(&db, &reading, &pod_id).unwrap_err();

    assert!(err.downcast_ref::<Unrecoverable>().is_some(), "{err:#}");
    assert_eq!(pod_status(&db, &pod_id), "terminated");
}

/// A warm row another process closed while its pod was being probed is not adopted from what was seen before.
/// Mutation: let `claim_pod` take the pod without the probed warm row and the exec runs on it.
#[test]
fn a_warm_row_closed_while_its_pod_is_probed_is_not_adopted() {
    let (db, cloud, image) = warm_pod_fixture(true);
    let closes = |_: &str, _: u16| {
        let seen = db.find_warm_execs(&image).unwrap().remove(0);
        assert!(db.try_abort_warm_exec(&seen).unwrap());
        true
    };

    let pod = acquire_exec_pod(
        &db,
        &cloud,
        &MockRegistry::resolving_to(DIGEST),
        &exec_args_with(&CREATE),
        "exec-1",
        &WarmProbe {
            reachable: &closes,
            pause: Duration::ZERO,
        },
        &HashMap::new(),
        Duration::ZERO,
    )
    .unwrap();

    assert_ne!(pod.pod_id, "pod-warm");
}

/// A run that was ended while it probed the warm pod (`reap --all`) does not take it: the warm row stays, so its
/// window still ends the pod. Mutation: let `claim_pod` go on when it updated no run and the warm row is closed in
/// favour of a dead run.
#[test]
fn a_run_ended_while_it_probes_the_warm_pod_does_not_take_it() {
    let (db, cloud, image) = warm_pod_fixture(true);
    let ends = |_: &str, _: u16| {
        db.set_status("exec-1", "aborted").unwrap();
        true
    };

    let acquired = acquire_exec_pod(
        &db,
        &cloud,
        &MockRegistry::resolving_to(DIGEST),
        &exec_args_with(&CREATE),
        "exec-1",
        &WarmProbe {
            reachable: &ends,
            pause: Duration::ZERO,
        },
        &HashMap::new(),
        Duration::ZERO,
    );

    assert!(acquired.map_or(true, |pod| pod.pod_id != "pod-warm"));
    assert_eq!(db.find_warm_execs(&image).unwrap()[0].run_id, "exec-warm");
}

/// A pod the ledger already shows gone (a list no longer shows it) latches nothing when its delete fails or cannot
/// be sent, but its record stays: the list may have been wrong, and the next pass sends the delete. Mutations:
/// latch without reading the ledger again and a halt is latched for a pod nobody may be billed for; close the row
/// there and no later pass sends a delete.
#[test]
fn a_failed_delete_of_a_pod_already_recorded_gone_latches_nothing() {
    let (db, cloud, pod_id) = warm_pod(-1);
    reconcile_listed(&db, &[], now_secs() + 120).unwrap();
    assert!(live_in_ledger(&db).is_empty(), "recorded gone");

    let no_key = || -> Result<FakePods> { Err(anyhow!("RUNPOD_API_KEY is not set")) };
    cmd_reconcile(&db, no_key()).unwrap_err();

    assert!(db.spend_halt().unwrap().is_none());
    assert_eq!(run_status(&db, "exec-1"), "warm");
    assert_eq!(
        deleted_at(&db, &cloud, now_secs()),
        std::slice::from_ref(&pod_id)
    );
    assert_eq!(
        *cloud.deleted.borrow(),
        [pod_id],
        "the omitted pod got its delete"
    );
    assert_eq!(run_status(&db, "exec-1"), "aborted");
}

/// The same when another process's delete is recorded while this one's fails.
#[test]
fn a_delete_that_loses_to_another_processs_delete_latches_nothing() {
    let (db, cloud, pod_id) = warm_pod(-1);

    let deleted = delete_expired_warm_pods(&db, now_secs(), |id| {
        db.pod_confirmed_deleted(id, now_secs())?;
        Err(anyhow!("delete_pod {id} request: timed out"))
    })
    .unwrap();

    assert!(deleted.is_empty(), "{deleted:?}");
    assert!(db.spend_halt().unwrap().is_none());
    assert_eq!(run_status(&db, "exec-1"), "warm");
    assert_eq!(deleted_at(&db, &cloud, now_secs()), [pod_id]);
    assert_eq!(run_status(&db, "exec-1"), "aborted");
}
