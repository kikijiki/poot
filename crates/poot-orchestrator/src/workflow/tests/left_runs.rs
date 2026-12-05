//! A run another process left is ended only once it is taken (POOT-1721): abandoning a dead sweep, and aborting one
//! a `run` finds it cannot resume. Both ask RunPod before they act. Here another process claims the run or its pod
//! during that read, or tries to during the delete.

use super::pod_limits::{Account, HOUR};
use super::warm_window::DuringRead;
use super::*;
use crate::db::ClaimRefused;

/// A dead sweep that started long before [`LATER`], so a pass then finds it past the resume window.
const SWEEP: &str = "run-1000-1";
const LATER: u64 = 900_100;

/// How another process takes the pod of a dead sweep.
#[derive(Debug, Clone, Copy)]
enum Claim {
    /// A `run` of the same request resumes the sweep itself.
    Resume,
    /// A `run --reuse-pod` takes the pod for a run of its own.
    Reuse,
}

/// The process that takes it: not this one, and not one that can be proven gone.
fn claimant() -> ExecOwner {
    foreign_owner(7)
}

/// Another process's claim of `pod-1`, which the dead sweep `sweep` records: the run that holds it, or the refusal.
fn claim(
    db: &Db,
    how: Claim,
    sweep: &str,
    admit: ClaimAdmission<'_>,
) -> std::result::Result<String, ClaimRefused> {
    let (run_id, recorded) = match how {
        Claim::Resume => (sweep, dead_owner()),
        Claim::Reuse => {
            stored_sweep(db, "run-reuse", &run_args(&[]), &[], &claimant(), None);
            ("run-reuse", claimant())
        }
    };
    let claim = PodClaim {
        run_id,
        recorded: &recorded,
        owner: &claimant(),
        pod_id: "pod-1",
        endpoint: Some(("1.2.3.4", 40022)),
        warm: None,
    };
    db.claim_pod(&claim, admit)
        .unwrap()
        .map(|_| run_id.to_string())
}

/// A run, and the pod record it names.
#[derive(Debug, PartialEq)]
struct Holding {
    status: String,
    owner: Option<ExecOwner>,
    pod: Option<String>,
    record: Option<(String, Option<String>)>,
}

fn holding(db: &Db, run_id: &str) -> Holding {
    let pod = db.pod_id_for_run(run_id).unwrap();
    Holding {
        status: db.run_status(run_id).unwrap().unwrap(),
        owner: db.run_owner(run_id).unwrap(),
        record: pod.as_deref().map(|id| {
            let record = db.pod_record(id).unwrap().unwrap();
            (record.status, record.current_run)
        }),
        pod,
    }
}

/// The dead sweep [`SWEEP`] of a plain `run`, recording `pod-1`.
fn dead_sweep_on_pod_1() -> Db {
    let db = Db::open(":memory:").unwrap();
    stored_sweep(
        &db,
        SWEEP,
        &run_args(&[]),
        &[],
        &dead_owner(),
        Some("pod-1"),
    );
    db
}

/// What RunPod has of the dead sweep's pod when a `run` asks, such that it does not resume onto it.
#[derive(Debug, Clone, Copy)]
enum Unresumable {
    /// No pod of that id.
    NotFound,
    /// Running with no ssh endpoint past this command's provision window. A command with a longer
    /// `--provision-timeout-s` still waits for it.
    NoEndpoint,
}

fn unresumable(db: &Db, state: Unresumable) -> FakePods {
    let cloud = FakePods::default();
    if matches!(state, Unresumable::NoEndpoint) {
        cloud.seed("pod-1", "poot-orch-x-i1", false);
        db.set_pod_times("pod-1", "2026-01-01T00:00:00Z", "2026-01-01T00:00:00Z")
            .unwrap();
    }
    cloud
}

fn abandon<P: PodApi + ?Sized>(db: &Db, pods: &P) -> usize {
    abandon_zombies(db, Some(pods), LATER, RESUME_WINDOW_S, |o| {
        o.local_liveness()
    })
    .unwrap()
}

fn resolve<P: PodCreate + ?Sized>(db: &Db, pods: &P) -> (Run, Option<(String, u16)>) {
    resolve_run(db, pods, &run_args(&[]), &[], "abc", Duration::ZERO).unwrap()
}

/// A dead sweep past the resume window, whose pod another process claims while the pass reads it, is not
/// abandoned: nothing is deleted and the claim stands, whether the pod answered as running or as not found.
/// Mutations: end the sweep without `swap_run_owner`; take it after the pod is deleted; let `swap_run_owner` write
/// whatever owner the row records, or a finished row.
#[test]
fn a_pod_claimed_while_it_is_read_is_not_abandoned() {
    for how in [Claim::Resume, Claim::Reuse] {
        for listed in [true, false] {
            let db = dead_sweep_on_pod_1();
            let cloud = FakePods::default();
            if listed {
                cloud.seed("pod-1", "poot-orch-x-i1", true);
            }
            let taken = RefCell::new(None);
            let claims = || {
                let run = claim(&db, how, SWEEP, unbudgeted()).unwrap();
                *taken.borrow_mut() = Some((holding(&db, &run), run));
            };

            let abandoned = abandon(
                &db,
                &DuringRead {
                    pods: &cloud,
                    happens: &claims,
                },
            );

            let case = format!("{how:?}, listed: {listed}");
            let (left, run) = taken.into_inner().expect("the pod was read");
            assert!(cloud.deleted.borrow().is_empty(), "{case}: deleted");
            assert_eq!(holding(&db, &run), left, "{case}");
            assert_eq!(abandoned, 0, "{case}");
            if matches!(how, Claim::Reuse) {
                assert_eq!(holding(&db, SWEEP).status, "aborted", "{case}");
            }
        }
    }
}

/// A sweep with no pod is read from the same stale list: one another process resumes, or one a resolved create
/// puts a pod on, while an earlier sweep's pod is read, is left alone. Mutations: take it whatever owner the row
/// records; drop the pod comparison from `swap_run_owner`.
#[test]
fn a_sweep_without_a_pod_that_changes_during_a_read_is_not_abandoned() {
    for resumed in [true, false] {
        let db = Db::open(":memory:").unwrap();
        let args = run_args(&[]);
        stored_sweep(&db, "run-1000-0", &args, &[], &dead_owner(), Some("pod-0"));
        db.set_created_at("run-1000-0", "2026-01-01T00:00:00Z")
            .unwrap();
        stored_sweep(&db, SWEEP, &args, &[], &dead_owner(), None);
        let cloud = FakePods::default();
        let left = RefCell::new(None);
        let happens = || {
            if resumed {
                db.set_owner(SWEEP, &claimant()).unwrap();
            } else {
                db.attach_pod_to_unfinished_run(SWEEP, "pod-0").unwrap();
            }
            *left.borrow_mut() =
                Some((db.run_status(SWEEP).unwrap(), db.run_owner(SWEEP).unwrap()));
        };

        let abandoned = abandon(
            &db,
            &DuringRead {
                pods: &cloud,
                happens: &happens,
            },
        );

        let (status, owner) = left.into_inner().expect("the earlier pod was read");
        assert_eq!(db.run_status(SWEEP).unwrap(), status, "resumed: {resumed}");
        assert_eq!(db.run_owner(SWEEP).unwrap(), owner, "resumed: {resumed}");
        assert_eq!(abandoned, 1, "only the earlier sweep, resumed: {resumed}");
    }
}

/// A `run` that finds a dead sweep's pod gone does not abort the sweep when another process claimed it during that
/// read: nothing is deleted, the claim stands, and the `run` goes on to a run of its own. Mutations: delete and
/// close without taking the run; take it after the delete.
#[test]
fn a_resume_that_finds_the_pod_gone_leaves_a_run_claimed_meanwhile() {
    for how in [Claim::Resume, Claim::Reuse] {
        for state in [Unresumable::NotFound, Unresumable::NoEndpoint] {
            let db = dead_sweep_on_pod_1();
            let cloud = unresumable(&db, state);
            let taken = RefCell::new(None);
            let claims = || {
                let run = claim(&db, how, SWEEP, unbudgeted()).unwrap();
                *taken.borrow_mut() = Some((holding(&db, &run), run));
            };

            let (own, endpoint) = resolve(
                &db,
                &DuringRead {
                    pods: &cloud,
                    happens: &claims,
                },
            );

            let case = format!("{how:?}, {state:?}");
            let (left, run) = taken.into_inner().expect("the pod was read");
            assert!(cloud.deleted.borrow().is_empty(), "{case}: deleted");
            assert_eq!(holding(&db, &run), left, "{case}");
            assert_ne!(own.id, run, "{case}");
            assert_eq!((own.pod_id, endpoint), (None, None), "{case}");
        }
    }
}

/// A resume that is refused because the pod is past its limit takes the run before it deletes the pod too: another
/// process that resumed the sweep just inside the limit, while this one read the pod, keeps both. Through the real
/// [`SpendGuard`] against the Runpod mock. Mutation: delete and close without taking the run.
#[test]
fn a_resume_of_a_pod_past_its_limit_leaves_a_run_claimed_meanwhile() {
    let account = Account::new();
    let args = run_args_3090(&[]);
    account.dead_sweep(&args, 1.0, 2 * HOUR);
    // The other process claims half an hour into the pod's hour, for less than is left of it.
    let (early, offset) = account.plan(0.1, 100.0);
    offset.set(-90 * 60);
    let (late, _) = account.plan(3.0, 100.0);
    let left = RefCell::new(None);
    let claims = || {
        let run = claim(&account.db, Claim::Resume, "run-1", early.claim_admission()).unwrap();
        *left.borrow_mut() = Some(holding(&account.db, &run));
    };
    let reading = DuringRead {
        pods: &late,
        happens: &claims,
    };

    let (own, _) = resolve_run(
        &account.db,
        &reading,
        &args,
        &named_models(&["m"]),
        "abc",
        Duration::ZERO,
    )
    .unwrap();

    assert_eq!(account.deletes(), 0);
    assert_eq!(
        holding(&account.db, "run-1"),
        left.into_inner().expect("the pod was read")
    );
    assert_ne!(own.id, "run-1");
}

/// A provider on which something else happens while a pod is being deleted.
pub(super) struct DuringDelete<'a, P = FakePods> {
    pub(super) pods: &'a P,
    pub(super) happens: &'a dyn Fn(),
}

impl<P: PodApi> PodApi for DuringDelete<'_, P> {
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
        (self.happens)();
        self.pods.delete_pod(id)
    }
}

impl<P: PodCreate> PodCreate for DuringDelete<'_, P> {
    fn create_pod(&self, _spec: &CreateSpec<'_>) -> Result<Pod> {
        unimplemented!("nothing rents")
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

/// From the take on, nothing claims the run or its pod: a claim made while the delete is at RunPod is refused, by an
/// abandoning pass and by a `run` aborting the sweep. Mutation: only read the owner again before the delete, without
/// writing this process as the owner.
#[test]
fn a_claim_during_the_delete_is_refused() {
    for how in [Claim::Resume, Claim::Reuse] {
        for abandoning in [true, false] {
            let db = dead_sweep_on_pod_1();
            let cloud = unresumable(&db, Unresumable::NoEndpoint);
            let told = RefCell::new(None);
            let claims = || *told.borrow_mut() = Some(claim(&db, how, SWEEP, unbudgeted()));
            let deleting = DuringDelete {
                pods: &cloud,
                happens: &claims,
            };

            if abandoning {
                abandon(&db, &deleting);
            } else {
                resolve(&db, &deleting);
            }

            let case = format!("{how:?}, abandoning: {abandoning}");
            let expected = match how {
                Claim::Resume => ClaimRefused::Changed,
                Claim::Reuse => ClaimRefused::Held(SWEEP.into()),
            };
            assert_eq!(
                told.into_inner().expect("the pod was deleted"),
                Err(expected),
                "{case}"
            );
            assert_eq!(*cloud.deleted.borrow(), ["pod-1"], "{case}");
            let status = if abandoning { "abandoned" } else { "aborted" };
            assert_eq!(holding(&db, SWEEP).status, status, "{case}");
        }
    }
}

/// A delete RunPod refuses leaves the sweep as the gone process left it, although this process took it and lives on:
/// the next pass takes it again. Mutation: keep the run after a refused delete.
#[test]
fn a_refused_delete_hands_an_abandoned_sweep_back() {
    let db = dead_sweep_on_pod_1();
    let cloud = FakePods::refusing_deletes();
    cloud.seed("pod-1", "poot-orch-x-i1", true);
    let before = holding(&db, SWEEP);

    assert_eq!(abandon(&db, &cloud), 0);
    assert_eq!(holding(&db, SWEEP), before);

    cloud.refuse_delete.set(false);
    assert_eq!(abandon(&db, &cloud), 1);
    assert_eq!(*cloud.deleted.borrow(), ["pod-1"]);
}
