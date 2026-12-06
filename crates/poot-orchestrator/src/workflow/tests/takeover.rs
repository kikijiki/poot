//! Every way a run takes a pod another process left (POOT-1717, POOT-1718): `run --reuse-pod`, the resume of a
//! dead sweep, and what each leaves behind when it is refused. Through the real [`SpendGuard`] against the Runpod
//! mock.

use super::pod_limits::{Account, HOUR, claim_pod_1, exec_on_a_pod, limit_of_pod_1};
use super::warm_window::DuringRead;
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

    /// The sweeps a later `run` of `args` could resume, whoever owns them.
    fn resumable(&self, args: &RunArgs) -> Vec<String> {
        let request = requested_run(args, &named_models(&["m"]), "abc", "asker".into());
        self.db
            .resumable_runs(&request, |_| OwnerLiveness::Dead)
            .unwrap()
            .into_iter()
            .map(|(run, _)| run.id)
            .collect()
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

/// A run id carries the second and the pid, so two `run`s of this one process must not start in one second.
#[expect(
    clippy::disallowed_methods,
    reason = "legacy takeover test waits for next unix second for unique run id"
)]
fn next_second() {
    let second = now_secs();
    while now_secs() == second {
        std::thread::sleep(Duration::from_millis(20));
    }
}

fn refused(result: Result<(Run, Option<(String, u16)>)>) -> String {
    let error = result.unwrap_err();
    assert!(error.downcast_ref::<Unrecoverable>().is_some(), "{error:#}");
    format!("{error:#}")
}

/// A refused `run --reuse-pod` leaves nothing a rerun resumes into a rental: the same command refuses again, and
/// with room it takes the pod it names. Mutation: leave the refused run's row as it was created.
#[test]
fn a_refused_reuse_leaves_nothing_a_rerun_rents_for() {
    let account = Account::new();
    account.warm_pod(1.5, HOUR);
    let args = run_args_3090(&["--reuse-pod", "pod-1"]);
    let (poor, _) = account.plan(3.0, 0.65);

    let first = refused(resolve(&account, &poor, &args));
    assert!(first.contains("budget"), "{first}");
    assert_eq!(account.resumable(&args), [""; 0], "left to be resumed");
    next_second();
    let again = refused(resolve(&account, &poor, &args));
    assert!(again.contains("budget"), "{again}");

    next_second();
    let (rich, _) = account.plan(3.0, 100.0);
    let (run, endpoint) = resolve(&account, &rich, &args).unwrap();
    assert_eq!(run.pod_id.as_deref(), Some("pod-1"));
    assert!(endpoint.is_some());
    assert_eq!(account.creates(), 1, "only the pod's own create");
}

/// Every other way `--reuse-pod` refuses after it recorded its run closes that run too. Mutation: close the run
/// only when the claim refused.
#[test]
fn every_refusal_of_a_reuse_closes_its_run() {
    let cases: [(&str, &[&str], u32); 3] = [
        ("no such live pod", &["--reuse-pod", "pod-9"], 0),
        (
            "over --max-price-per-hour",
            &["--reuse-pod", "pod-1", "--max-price-per-hour", "0.1"],
            0,
        ),
        ("with no SSH endpoint", &["--reuse-pod", "pod-1"], 99),
    ];
    for (why, extra, booting_reads) in cases {
        let account = Account::new();
        account.warm_pod(1.5, HOUR);
        account.mock.state.lock().unwrap().booting_reads = booting_reads;
        let args = run_args_3090(extra);
        let (guard, _) = account.plan(3.0, 100.0);

        let error = refused(resolve(&account, &guard, &args));

        assert!(error.contains(why), "{error}");
        assert_eq!(account.resumable(&args), [""; 0], "{why}");
        assert_eq!(account.creates(), 1, "{why}");
    }
}

/// `--reuse-pod` binds a resumed run too: a dead sweep of this request with no pod takes the named one, and a
/// refusal leaves that sweep as it was, to be refused again. Mutation: resume a run with no pod without reading
/// `--reuse-pod`.
#[test]
fn a_resumed_run_takes_the_pod_reuse_names() {
    let account = Account::new();
    account.warm_pod(1.5, HOUR);
    let args = run_args_3090(&["--reuse-pod", "pod-1"]);
    stored_sweep(
        &account.db,
        "run-1",
        &args,
        &named_models(&["m"]),
        &dead_owner(),
        None,
    );

    let (poor, _) = account.plan(3.0, 0.01);
    for _ in 0..2 {
        refused(resolve(&account, &poor, &args));
        assert_eq!(account.resumable(&args), ["run-1"]);
    }
    let (rich, _) = account.plan(3.0, 100.0);
    let (run, endpoint) = resolve(&account, &rich, &args).unwrap();

    assert_eq!(run.id, "run-1");
    assert_eq!(run.pod_id.as_deref(), Some("pod-1"));
    assert!(endpoint.is_some());
    assert_eq!(account.creates(), 1);
}

/// A dead sweep of the same request that holds another pod is not what `--reuse-pod` names: it is left alone and a
/// new run takes the named pod. Mutation: reattach to whatever pod a resumable run holds.
#[test]
fn a_reuse_leaves_a_dead_run_that_holds_another_pod() {
    let account = Account::new();
    account.warm_pod(1.5, HOUR);
    let args = run_args_3090(&["--reuse-pod", "pod-1"]);
    let held = account.dead_sweep(&args, 3.0, 60);
    assert_eq!(held, "pod-2");
    let (guard, _) = account.plan(3.0, 100.0);

    let (run, _) = resolve(&account, &guard, &args).unwrap();

    assert_ne!(run.id, "run-1");
    assert_eq!(run.pod_id.as_deref(), Some("pod-1"));
    assert_eq!(account.status("run-1"), "sweeping");
    assert_eq!(account.db.run_owner("run-1").unwrap(), Some(dead_owner()));
    assert_eq!(account.db.pod_id_for_run("run-1").unwrap(), Some(held));
}

/// POOT-1718: a pod `run --reuse-pod` takes from a dead sweep is that sweep's no longer. Rerunning the sweep's
/// request gets a run of its own, and the day-old sweep is not abandoned with the pod under the run that has it.
/// Mutation: leave the other unfinished rows of a claimed pod as they are.
#[test]
fn a_dead_sweep_whose_pod_another_run_took_never_reattaches() {
    let account = Account::new();
    let args = run_args_3090(&[]);
    account.dead_sweep(&args, 12.0, HOUR);
    let taker = run_args_3090(&["--reuse-pod", "pod-1", "--repeats", "2"]);
    let (guard, _) = account.plan(12.0, 100.0);
    let (taken, _) = resolve(&account, &guard, &taker).unwrap();
    account.db.set_status(&taken.id, "sweeping").unwrap();

    next_second();
    let (rerun, endpoint) = resolve(&account, &guard, &args).unwrap();
    let in_a_day = now_secs() as u64 + 25 * 3600;
    abandon_zombies(&account.db, Some(&guard), in_a_day, RESUME_WINDOW_S, |o| {
        o.local_liveness()
    })
    .unwrap();

    assert_ne!(rerun.id, "run-1", "reattached to the pod another run has");
    assert_eq!(rerun.pod_id, None);
    assert_eq!(endpoint, None);
    assert_eq!(account.status("run-1"), "aborted");
    assert_eq!(account.deletes(), 0);
    assert_eq!(
        account.db.pod_record("pod-1").unwrap().unwrap().current_run,
        Some(taken.id)
    );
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

/// The pod's own timer never fires after the pod's limit: an `exec` whose `--pod-ttl` asks for ten hours on a pod
/// held for a quarter of one arms at most that. Mutation: arm the timer without reading the ledger.
#[test]
fn the_pods_own_timer_never_fires_after_its_limit() {
    let account = Account::new();
    let (guard, _) = account.plan(0.25, 100.0);
    let pod = exec_on_a_pod(&account.db, &guard, "exec-1");
    let remote = LocalPod::new(0);
    let logpath = unique_temp_dir("log").join("exec-1.log");

    let before = now_secs();
    exec_on_pod(
        &account.db,
        &guard,
        &remote,
        &exec_args_with(&["--cmd", "true", "--pod-ttl", "600"]),
        "exec-1",
        &logpath,
        &pod,
    )
    .result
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

/// `exec` after a refused claim goes on to rent, where the same halt refuses the create: nothing is rented, and
/// the warm pod is as it was. Mutation: adopt the pod although its claim was refused.
#[test]
fn an_exec_refused_its_warm_pod_under_a_halt_rents_nothing() {
    let account = Account::new();
    account.warm_pod(1.5, HOUR);
    let limit = limit_of_pod_1(&account.db);
    account
        .db
        .latch_halt(HaltKind::Drain, "a human said so", now_secs())
        .unwrap();
    let (guard, _) = account.plan(3.0, 100.0);

    let error = acquire_exec_pod(
        &account.db,
        &guard,
        &MockRegistry::resolving_to(DIGEST),
        &exec_args_with(&["--cmd", "true", "--min-cuda-version", "12.0"]),
        "exec-2",
        &WarmProbe {
            reachable: &|_, _| true,
            pause: Duration::ZERO,
        },
        &HashMap::new(),
        Duration::ZERO,
    )
    .err()
    .expect("no pod");

    let error = format!("{error:#}");
    assert!(error.contains("spend halt latched (drain"), "{error}");
    assert_eq!((account.creates(), account.deletes()), (1, 0));
    assert_eq!(account.status("exec-1"), "warm");
    assert_eq!(account.status("exec-2"), "failed");
    assert_eq!(limit_of_pod_1(&account.db), limit);
}

/// A `run` that may not take the idle pod it picked goes on to provision, leaving that pod idle as it was.
/// Mutation: fail the run on a refusal of a pod nobody named.
#[test]
fn a_run_refused_the_idle_pod_goes_on_to_provision() {
    let account = Account::new();
    let earlier = run_args_3090(&["--repeats", "3"]);
    account.dead_sweep(&earlier, 1.5, HOUR);
    account
        .db
        .set_pod_endpoint("pod-1", "1.2.3.4", 40001)
        .unwrap();
    account.db.release_pod("pod-1").unwrap();
    account.db.set_status("run-1", "done").unwrap();
    let limit = limit_of_pod_1(&account.db);
    account
        .db
        .latch_halt(HaltKind::Drain, "a human said so", now_secs())
        .unwrap();
    let (guard, _) = account.plan(3.0, 100.0);

    let (run, endpoint) = resolve(&account, &guard, &run_args_3090(&[])).unwrap();

    assert_eq!((run.pod_id, endpoint), (None, None));
    assert_eq!(
        account.db.pod_record("pod-1").unwrap().unwrap().status,
        "idle"
    );
    assert_eq!(limit_of_pod_1(&account.db), limit);

    // The pod was picked and refused, not overlooked: with the halt cleared the next run takes it.
    account
        .db
        .clear_halt_by_id(1, "lifted", now_secs())
        .unwrap();
    next_second();
    let (taken, _) = resolve(&account, &guard, &run_args_3090(&["--repeats", "2"])).unwrap();
    assert_eq!(taken.pod_id.as_deref(), Some("pod-1"));
}

/// A pod an earlier `--keep-pod` run released to idle, billing `cost` per hour, recorded `at` (which orders the
/// idle pods, oldest first).
fn kept_pod(db: &Db, id: &str, cost: Option<f64>, at: &str) {
    db.create_pod_record(id, "H100", "SECURE", cost, &run_args(&[]).image)
        .unwrap();
    db.set_pod_endpoint(id, "1.2.3.4", 40022).unwrap();
    db.release_pod(id).unwrap();
    db.set_pod_times(id, at, at).unwrap();
}

/// What RunPod answers a `run` that reads the idle pod it picked.
#[derive(Debug, Clone, Copy)]
enum IdleAnswer {
    /// The read fails: nothing is said of the pod.
    FailedRead,
    /// Running, publishing no ssh endpoint.
    NoEndpoint,
    /// Stopped: the pod exists.
    Exited,
    /// 404.
    NotFound,
    /// The pod, permanently deleted.
    Terminated,
}

/// A `run` that cannot take the idle pod it picked leaves it recorded idle, so no `reap` takes it, unless RunPod
/// answered that the pod is gone. A gone pod's record keeps its time, where the dashboard ends its billing span.
/// Mutations: record the pod terminated after any read that gives no endpoint; count a stopped pod as gone; count
/// only a 404 as gone; record a gone pod with `set_pod_status`.
#[test]
fn only_an_answer_that_an_idle_pod_is_gone_ends_its_protection() {
    const KEPT_AT: &str = "2026-01-01T00:00:00Z";
    for answer in [
        IdleAnswer::FailedRead,
        IdleAnswer::NoEndpoint,
        IdleAnswer::Exited,
        IdleAnswer::NotFound,
        IdleAnswer::Terminated,
    ] {
        let db = Db::open(":memory:").unwrap();
        kept_pod(&db, "pod-kept", None, KEPT_AT);
        let name = db.pod_owner_prefix().unwrap().intent_name(1);
        let cloud = FakePods::default();
        let mut gone = false;
        match answer {
            IdleAnswer::FailedRead => {
                cloud.seed("pod-kept", &name, true);
                cloud.refuse_next_reads.set(1);
            }
            IdleAnswer::NoEndpoint => cloud.seed("pod-kept", &name, false),
            IdleAnswer::Exited => {
                cloud.seed("pod-kept", &name, true);
                cloud
                    .statuses
                    .borrow_mut()
                    .insert("pod-kept".into(), PodStatus::Exited);
            }
            IdleAnswer::NotFound => gone = true,
            IdleAnswer::Terminated => {
                cloud.seed("pod-kept", &name, false);
                cloud
                    .statuses
                    .borrow_mut()
                    .insert("pod-kept".into(), PodStatus::Terminated);
                gone = true;
            }
        }

        let (run, endpoint) =
            resolve_run(&db, &cloud, &run_args(&[]), &[], "abc", Duration::ZERO).unwrap();

        assert_eq!((run.pod_id, endpoint), (None, None), "{answer:?}");
        let record = db.pod_record("pod-kept").unwrap().unwrap();
        let expected = if gone { "terminated" } else { "idle" };
        assert_eq!(record.status, expected, "{answer:?}");
        assert_eq!(
            db.reap_protection()
                .unwrap()
                .pod_ids
                .contains(&"pod-kept".to_string()),
            !gone,
            "{answer:?}"
        );
        if gone {
            assert_eq!(record.updated_at, KEPT_AT, "{answer:?}");
        } else {
            reap(&db, &cloud, false).unwrap();
            assert!(cloud.deleted.borrow().is_empty(), "{answer:?}: reaped");
        }
    }
}

/// Why a `run` cannot take the older of two idle pods.
#[derive(Debug, Clone, Copy)]
enum Untakeable {
    OverThePriceCap,
    FailedRead,
    Gone,
    /// A live run records it, so the claim is refused.
    Held,
}

/// An idle pod a `run` cannot take does not hide a younger one: the run takes that and rents nothing. Mutation: give
/// up on the idle pods at the first that cannot be taken, at each of the places one is passed over.
#[test]
fn an_idle_pod_that_cannot_be_taken_does_not_hide_the_next() {
    for older in [
        Untakeable::OverThePriceCap,
        Untakeable::FailedRead,
        Untakeable::Gone,
        Untakeable::Held,
    ] {
        let db = Db::open(":memory:").unwrap();
        let args = run_args(&["--max-price-per-hour", "1.0"]);
        if matches!(older, Untakeable::Held) {
            stored_sweep(&db, "run-live", &args, &[], &live_owner(), None);
        }
        let cost = matches!(older, Untakeable::OverThePriceCap).then_some(2.0);
        kept_pod(&db, "pod-old", cost, "2026-01-01T00:00:00Z");
        kept_pod(&db, "pod-new", None, "2026-01-02T00:00:00Z");
        let cloud = FakePods::default();
        if !matches!(older, Untakeable::Gone) {
            cloud.seed("pod-old", "poot-orch-x-i1", true);
        }
        cloud.seed("pod-new", "poot-orch-x-i2", true);
        match older {
            Untakeable::OverThePriceCap | Untakeable::Gone => {}
            Untakeable::FailedRead => cloud.refuse_next_reads.set(1),
            Untakeable::Held => db.set_pod("run-live", "pod-old", None, None).unwrap(),
        }

        let (run, endpoint) = resolve_run(
            &db,
            &cloud,
            &args,
            &named_models(&["m"]),
            "abc",
            Duration::ZERO,
        )
        .unwrap();

        assert_eq!(run.pod_id.as_deref(), Some("pod-new"), "{older:?}");
        assert!(endpoint.is_some(), "{older:?}");
        assert_eq!(cloud.created.get(), 0, "{older:?}");
        let expected = match older {
            Untakeable::Gone => "terminated",
            _ => "idle",
        };
        assert_eq!(
            db.pod_record("pod-old").unwrap().unwrap().status,
            expected,
            "{older:?}"
        );
    }
}
