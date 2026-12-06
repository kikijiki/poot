//! Resume of a dead sweep and what it leaves behind when refused (POOT-1717, POOT-1718). Through the real
//! [`SpendGuard`] against the Runpod mock.

use super::DuringRead;
use super::pod_limits::{Account, HOUR, claim_pod_1, limit_of_pod_1, rent_sweep_pod};
use super::*;
use crate::db::HaltKind;

impl Account {
    /// The sweep `run-1` of `args`: it rented a pod `ago` seconds ago as a plan that holds it for `hours`, and
    /// its process is gone.
    pub(super) fn dead_sweep(&self, args: &RunArgs, hours: f64, ago: i64) -> String {
        let (renter, offset) = self.plan(hours, 100.0);
        offset.set(-ago);
        stored_sweep(
            &self.db,
            "run-1",
            args,
            &named_models(&["m"]),
            &live_owner(),
            None,
        );
        let (pod, host, port) = provision(
            &renter,
            args,
            "ssh-ed25519 AAAA",
            "run-1",
            &self.db,
            &SystemClock::start(),
            Duration::ZERO,
        )
        .unwrap();
        self.db
            .set_pod("run-1", &pod, Some(&host), Some(port))
            .unwrap();
        self.db.assign_pod(&pod, "run-1").unwrap();
        self.db.set_owner("run-1", &dead_owner()).unwrap();
        pod
    }

    fn creates(&self) -> usize {
        self.mock.count("POST /v2/pods")
    }

    fn status(&self, run_id: &str) -> String {
        self.db.run_status(run_id).unwrap().unwrap()
    }
}

/// `run` of `args` up to the point where it has its run and, when it takes one, its pod.
fn resolve(
    account: &Account,
    guard: &SpendGuard<'_>,
    args: &RunArgs,
) -> Result<(Run, Option<(String, u16)>)> {
    resolve_run(
        &account.db,
        guard,
        args,
        &named_models(&["m"]),
        "abc",
        Duration::ZERO,
    )
}

fn refused(result: Result<(Run, Option<(String, u16)>)>) -> String {
    let error = result.unwrap_err();
    assert!(error.downcast_ref::<Unrecoverable>().is_some(), "{error:#}");
    format!("{error:#}")
}

/// A resume never takes a pod a live run records, whether the pod answers or is still booting: refused, with the
/// dead sweep as it was. Mutation: take a resumed run over by setting its owner, without the claim.
#[test]
fn a_resume_never_takes_a_pod_a_live_run_holds() {
    for booting_reads in [0, 1] {
        let account = Account::new();
        let args = run_args_3090(&[]);
        account.dead_sweep(&args, 3.0, 60);
        stored_sweep(&account.db, "run-2", &args, &[], &live_owner(), None);
        account.db.set_pod("run-2", "pod-1", None, None).unwrap();
        account.mock.state.lock().unwrap().booting_reads = booting_reads;
        let (guard, _) = account.plan(3.0, 100.0);

        let error = refused(resolve(&account, &guard, &args));

        assert!(error.contains("run-2"), "{error}");
        assert_eq!(account.db.run_owner("run-1").unwrap(), Some(dead_owner()));
        assert_eq!(account.deletes(), 0);
        assert_eq!(account.creates(), 1);
    }
}

/// Two processes resuming one dead sweep do not both get it: the one that finds it taken while it read the pod is
/// refused and leaves it to the other. Mutation: let `claim_pod` write the owner whatever the row records.
#[test]
fn a_resume_loses_to_a_process_that_took_the_run_first() {
    let db = Db::open(":memory:").unwrap();
    let args = run_args(&[]);
    stored_sweep(&db, "run-1", &args, &[], &dead_owner(), Some("pod-1"));
    let cloud = FakePods::default();
    cloud.seed("pod-1", "poot-orch-x-i1", true);
    let taken = || db.set_owner("run-1", &foreign_owner(7)).unwrap();
    let reading = DuringRead {
        pods: &cloud,
        happens: &taken,
    };

    let error = refused(resolve_run(
        &db,
        &reading,
        &args,
        &[],
        "abc",
        Duration::ZERO,
    ));

    assert!(error.contains("changed meanwhile"), "{error}");
    assert_eq!(db.run_owner("run-1").unwrap(), Some(foreign_owner(7)));
}

/// A resume of a run without a pod takes it only while it is still as the gone owner left it. While the resume reads
/// a newer dead sweep's pod, another process takes the older run, or a pod is recorded on it: the resume is refused,
/// rents nothing and leaves that run alone. Mutations: take the run by setting its owner; drop the pod comparison from
/// `swap_run_owner`.
#[test]
fn a_podless_resume_loses_to_what_happened_to_the_run_meanwhile() {
    for pod_recorded in [false, true] {
        let db = Db::open(":memory:").unwrap();
        let args = run_args(&[]);
        stored_sweep(&db, "run-1", &args, &[], &dead_owner(), None);
        db.set_created_at("run-1", "2026-01-01T00:00:00Z").unwrap();
        stored_sweep(&db, "run-2", &args, &[], &dead_owner(), Some("pod-gone"));
        let cloud = FakePods::default();
        let happens = || {
            if pod_recorded {
                db.set_pod("run-1", "pod-live", None, None).unwrap();
            } else {
                db.set_owner("run-1", &foreign_owner(7)).unwrap();
            }
        };
        let reading = DuringRead {
            pods: &cloud,
            happens: &happens,
        };

        let error = refused(resolve_run(
            &db,
            &reading,
            &args,
            &[],
            "abc",
            Duration::ZERO,
        ));

        assert!(error.contains("run-1"), "{error}");
        assert!(error.contains("changed meanwhile"), "{error}");
        let expected = if pod_recorded {
            dead_owner()
        } else {
            foreign_owner(7)
        };
        assert_eq!(db.run_owner("run-1").unwrap(), Some(expected));
        assert_eq!(cloud.created.get(), 0);
    }
}

/// A resume holds its pod for the new process's time: a pod rented for an hour and a half, resumed with a ten hour
/// sweep, is still there when the old limit has passed. Mutation: resume without the claim.
#[test]
fn a_resume_with_a_longer_timeout_holds_the_pod_for_it() {
    let account = Account::new();
    let args = run_args_3090(&[]);
    account.dead_sweep(&args, 1.5, HOUR);
    let longer = run_args_3090(&["--sweep-timeout-s", "36000"]);
    let (guard, offset) = account.plan(10.5, 100.0);

    let (run, endpoint) = resolve(&account, &guard, &longer).unwrap();
    assert_eq!(run.id, "run-1");
    assert!(endpoint.is_some());
    let limit = limit_of_pod_1(&account.db);
    assert!((limit - now_secs() - 37800).abs() <= 5, "{limit}");

    offset.set(HOUR);
    guard.tick().unwrap();
    assert_eq!(account.deletes(), 0);
}

/// A pod still booting is resumed through the same claim, before the wait for it. Mutation: claim only a pod that
/// has published its endpoint.
#[test]
fn a_booting_resume_holds_the_pod_for_its_own_time() {
    let account = Account::new();
    let args = run_args_3090(&[]);
    account.dead_sweep(&args, 0.5, 60);
    account.mock.state.lock().unwrap().booting_reads = 2;
    let (guard, _) = account.plan(3.0, 100.0);

    let (run, endpoint) = resolve(&account, &guard, &args).unwrap();

    assert_eq!(run.id, "run-1");
    assert!(endpoint.is_some());
    let limit = limit_of_pod_1(&account.db);
    assert!((limit - now_secs() - 3 * HOUR).abs() <= 5, "{limit}");
}

/// A resume that may not keep its pod changes nothing: the run stays the dead process's, the pod keeps its limit,
/// nothing is deleted or rented, the same command is refused again, and once the cause is gone it resumes.
/// Mutations: take the run over before the claim is admitted; go on to a new run after a refusal.
#[test]
fn a_refused_resume_leaves_the_run_and_its_pod() {
    let account = Account::new();
    let args = run_args_3090(&[]);
    account.dead_sweep(&args, 1.5, HOUR);
    let limit = limit_of_pod_1(&account.db);
    account
        .db
        .latch_halt(HaltKind::Drain, "a human said so", now_secs())
        .unwrap();
    let (guard, _) = account.plan(3.0, 100.0);

    for _ in 0..2 {
        let error = refused(resolve(&account, &guard, &args));
        for part in ["run-1", "pod-1", "halt", "run the same command again"] {
            assert!(error.contains(part), "no {part:?} in {error}");
        }
        assert_eq!(account.status("run-1"), "sweeping");
        assert_eq!(account.db.run_owner("run-1").unwrap(), Some(dead_owner()));
        assert_eq!(
            account.db.pod_id_for_run("run-1").unwrap().as_deref(),
            Some("pod-1")
        );
        assert_eq!(limit_of_pod_1(&account.db), limit);
        assert_eq!(account.db.recent_runs(10).unwrap().len(), 1);
        assert_eq!((account.creates(), account.deletes()), (1, 0));
    }

    account
        .db
        .clear_halt_by_id(1, "lifted", now_secs())
        .unwrap();
    assert_eq!(resolve(&account, &guard, &args).unwrap().0.id, "run-1");
}

/// POOT-1684 (item 1): when `get_pod` fails (`PodState::Unknown` -> `Resume::Leave`) on a dead-owner sweep's
/// recorded pod, `resolve_run` refuses as `Unrecoverable` without creating a second run row or buying a second
/// pod beside the possibly live one, leaving `run-1` and `pod-1` intact so a rerun reattaches once `get_pod`
/// answers again. Mutation: log and continue on `Resume::Leave` instead of returning an error.
#[test]
fn a_resume_whose_pod_cannot_be_read_refuses_instead_of_starting_a_new_run() {
    let account = Account::new();
    let args = run_args_3090(&[]);
    account.dead_sweep(&args, 3.0, 60);
    {
        let mut state = account.mock.state.lock().unwrap();
        state
            .next_gets
            .push_back(crate::runpod::mock::MockReply::problem(
                503,
                "gateway unavailable",
            ));
        state
            .next_gets
            .push_back(crate::runpod::mock::MockReply::problem(
                503,
                "gateway unavailable",
            ));
    }
    let (guard, _) = account.plan(3.0, 100.0);

    for _ in 0..2 {
        let error = refused(resolve(&account, &guard, &args));
        for part in ["run-1", "pod-1", "may still be alive", "nothing is rented"] {
            assert!(error.contains(part), "no {part:?} in {error}");
        }
        assert_eq!(account.status("run-1"), "sweeping");
        assert_eq!(account.db.run_owner("run-1").unwrap(), Some(dead_owner()));
        assert_eq!(
            account.db.pod_id_for_run("run-1").unwrap().as_deref(),
            Some("pod-1")
        );
        assert_eq!(
            account.db.recent_runs(10).unwrap().len(),
            1,
            "no second run row may be created while pod-1's state is unknown"
        );
        assert_eq!((account.creates(), account.deletes()), (1, 0));
    }

    let (resumed, endpoint) = resolve(&account, &guard, &args).unwrap();
    assert_eq!(resumed.id, "run-1");
    assert_eq!(resumed.pod_id.as_deref(), Some("pod-1"));
    assert!(endpoint.is_some());
    assert_eq!((account.creates(), account.deletes()), (1, 0));
}

/// A resumed run's budget has its own pod in it already, so the claim adds only the time it gains: an hour spent
/// and three to come are 0.88 at 0.22. Mutation: count the whole new time on top of the plan's own pod.
#[test]
fn a_resume_counts_its_own_pod_once() {
    for (budget, admitted) in [(0.89, true), (0.87, false)] {
        let account = Account::new();
        let args = run_args_3090(&[]);
        account.dead_sweep(&args, 1.5, HOUR);
        let (guard, _) = account.plan(3.0, budget);

        let result = resolve(&account, &guard, &args);

        match result {
            Ok((run, _)) => assert!(admitted && run.id == "run-1", "budget {budget}"),
            Err(e) => assert!(!admitted && format!("{e:#}").contains("budget"), "{e:#}"),
        }
    }
}

/// A pod past its limit is not resumed onto: it is deleted, as any tick would, its run aborted and a new run
/// started. Mutation: treat the pod's limit as one more refusal and leave the run.
#[test]
fn a_resume_of_a_pod_past_its_limit_ends_that_run() {
    let account = Account::new();
    let args = run_args_3090(&[]);
    account.dead_sweep(&args, 1.0, 2 * HOUR);
    let (guard, _) = account.plan(3.0, 100.0);

    let (run, endpoint) = resolve(&account, &guard, &args).unwrap();

    assert_ne!(run.id, "run-1");
    assert_eq!(endpoint, None);
    assert_eq!(account.status("run-1"), "aborted");
    assert_eq!(account.deletes(), 1);
}

/// The pod's own timer never fires after the pod's limit: `ready_pod` asking for ten hours on a pod held for a
/// quarter of one arms at most that. Mutation: arm the timer without reading the ledger.
#[test]
fn the_pods_own_timer_never_fires_after_its_limit() {
    let account = Account::new();
    let (guard, _) = account.plan(0.25, 100.0);
    let pod_id = rent_sweep_pod(&account.db, &guard, "run-1");
    let remote = LocalPod::new(0);

    let before = now_secs();
    ready_pod(
        &account.db,
        &pod_id,
        &remote,
        Duration::from_secs(30),
        Duration::from_secs(600 * 60),
    )
    .unwrap();
    let after = now_secs();

    let armed = remote.commands()[0].clone();
    let written = parse_written_deadline(&armed)
        .unwrap_or_else(|| panic!("expected /run/poot/deadline write, got {armed}"));
    assert!(
        (before + 890..=after + 900).contains(&written),
        "written={written}, expected in [{}, {}] ({armed})",
        before + 890,
        after + 900
    );
}

/// A pod this ledger holds no live create of has no limit a claim could keep it to, so none is admitted.
/// Mutation: admit a claim on a pod the ledger does not hold.
#[test]
fn a_pod_the_ledger_does_not_hold_is_not_claimed() {
    let account = Account::new();
    account
        .db
        .create_pod_record("pod-1", "RTX 3090", "SECURE", Some(0.22), "img")
        .unwrap();
    let (guard, _) = account.plan(1.0, 100.0);

    let refused = claim_pod_1(&account.db, &guard).unwrap_err();

    assert!(refused.to_string().contains("ledger"), "{refused}");
}
