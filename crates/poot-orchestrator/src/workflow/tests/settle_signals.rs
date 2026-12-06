//! Signals and unwinds arriving during [`settle_spend`] after normal pod finalization (`exec` and `run`,
//! POOT-1672).
//!
//! `settle_spend` can poll up to 8 minutes for Runpod's billing step to post after `exec_on_pod` or `finish_run`
//! has already finalized the pod and written `runs.status`. A signal or unwind arriving in that window must not
//! delete a kept-warm pod, a `LocalFault` result-recovery pod, or a pod another process already adopted, and must
//! not overwrite `"done"`.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender};

use super::pod_limits::HOUR;
use super::*;
use crate::runpod::RunPod;
use crate::runpod::mock::Mock;

const START_BALANCE: f64 = 50.0;
const GPU_PRICE: f64 = 8.76;
const DELETE_POD_1: &str = "DELETE /v2/pods/pod-1";
const EXEC_3090: [&str; 6] = [
    "--cmd",
    "true",
    "--min-cuda-version",
    "12.0",
    "--gpu-types",
    "NVIDIA GeForce RTX 3090",
];

/// A `Clock` that pauses inside `SpendGuard::settle`'s first `sleep`, holding neither the database lock nor the
/// mock's connection so a concurrent signal handler or adopting run executes against both freely.
struct PauseOnSettleSleep {
    entered: SyncSender<()>,
    release: std::sync::Mutex<Receiver<bool>>,
    slept: AtomicU64,
}

impl PauseOnSettleSleep {
    fn pair() -> (Arc<PauseOnSettleSleep>, Receiver<()>, SyncSender<bool>) {
        let (entered_tx, entered_rx) = mpsc::sync_channel(1);
        let (release_tx, release_rx) = mpsc::sync_channel(1);
        (
            Arc::new(PauseOnSettleSleep {
                entered: entered_tx,
                release: std::sync::Mutex::new(release_rx),
                slept: AtomicU64::new(0),
            }),
            entered_rx,
            release_tx,
        )
    }
}

impl Clock for PauseOnSettleSleep {
    fn now(&self) -> crate::clock::Timestamp {
        crate::clock::Timestamp::from_secs(self.slept.load(Ordering::SeqCst) as i64)
    }

    fn monotonic(&self) -> crate::clock::Tick {
        crate::clock::Tick::from_secs(self.slept.load(Ordering::SeqCst))
    }

    fn sleep_until(&self, target: crate::clock::Tick) {
        let now = self.monotonic();
        let d = target.saturating_duration_since(now);
        let _ = self.entered.try_send(());
        let unwind = self.release.lock().unwrap().recv().unwrap_or(false);
        if unwind {
            panic!("simulated panic during settle_spend");
        }
        self.slept.fetch_add(d.as_secs(), Ordering::SeqCst);
    }
}

fn lagging_mock() -> Mock {
    let mock = Mock::start();
    let mut state = mock.state.lock().unwrap();
    state.rented = Some(Vec::new());
    state.gpu_price = GPU_PRICE;
    state.balance = Some(START_BALANCE);
    drop(state);
    mock
}

fn session_with_offset<'a>(
    base: &str,
    db: &'a Db,
    state_db: &str,
    offset: Arc<AtomicI64>,
) -> (SpendGuard<'a>, Ticker) {
    let policy = SpendPolicy {
        budget_usd: 40.0,
        max_burn_usd_per_hour: 12.0,
        max_pod_age: Duration::from_secs(2 * HOUR as u64),
    };
    let guard = SpendGuard::new(
        RunPod::with_base("key".into(), base).unwrap(),
        db,
        policy,
        SpendLimits::STANDARD,
        move || now_secs() + offset.load(Ordering::SeqCst),
    );
    let ticker = Ticker::start(
        state_db.to_string(),
        RunPod::with_base("key".into(), base).unwrap(),
        policy,
        SpendLimits::STANDARD,
        guard.shared_plan(),
        Duration::from_secs(60),
        now_secs,
    );
    (guard, ticker)
}

/// POOT-1672 review (Finding 1, `exec`): once `exec_on_pod` has finalized the pod (`teardown_ok`),
/// `settle_exec_end` logs `pod_left` and disarms `exec_signal_handler` *before* entering `settle_spend`:
/// 1. `exec --keep-warm` logs its kept-warm notice before `settle_spend` waits, and a signal during `settle_spend`
///    leaves the pod alive and the row `'warm'`.
/// 2. If a second `exec` adopts that warm pod while the first is still in `settle_spend`, a signal on the first
///    neither deletes the second `exec`'s live pod nor overwrites the first `exec`'s `'done'` status.
/// 3. A completed non-warm `exec` keeps `'done'` when signalled during `settle_spend`.
#[test]
fn a_signal_while_exec_settles_leaves_warm_or_adopted_pods_and_final_status() {
    for (keep_warm, adopt_during_settle) in [(true, false), (true, true), (false, false)] {
        let dir = unique_temp_dir("exec-settle-sig");
        let state_db = dir.join("state.db").to_string_lossy().into_owned();
        let logpath = dir.join("exec-1.log");
        set_log_sink(&logpath);
        let mock = lagging_mock();
        let finalized = Arc::new(AtomicBool::new(false));
        let (pause_clock, entered_rx, release_tx) = PauseOnSettleSleep::pair();

        let worker = {
            let (state_db, base, logpath) = (state_db.clone(), mock.base.clone(), logpath.clone());
            let finalized = Arc::clone(&finalized);
            let pause_clock = Arc::clone(&pause_clock);
            std::thread::spawn(move || {
                let db = Db::open(&state_db).unwrap();
                let offset = Arc::new(AtomicI64::new(-720));
                let (rp, ticker) = session_with_offset(&base, &db, &state_db, Arc::clone(&offset));
                let mut extra = EXEC_3090.to_vec();
                if keep_warm {
                    extra.extend(["--keep-warm", "20"]);
                }
                let args = exec_args_with(&extra);
                let pod = acquire_exec_pod(
                    &db,
                    &rp,
                    &MockRegistry::resolving_to(DIGEST),
                    &args,
                    "exec-1",
                    &WarmProbe {
                        reachable: &|_, _| true,
                        pause: Duration::ZERO,
                    },
                    &HashMap::new(),
                    Duration::ZERO,
                )
                .unwrap();
                offset.store(0, Ordering::SeqCst);
                let remote = LocalPod::new(0);
                let end = exec_on_pod(&db, &rp, &remote, &args, "exec-1", &logpath, &pod);
                settle_exec_end(end, &finalized, &rp, ticker, &*pause_clock)
            })
        };

        entered_rx
            .recv_timeout(Duration::from_secs(10))
            .expect("entered settle_spend sleep");

        if keep_warm {
            let logged = std::fs::read_to_string(&logpath).unwrap();
            assert!(
                logged.contains("--keep-warm: pod pod-1 is kept warm"),
                "kept-warm notice must be logged before settle_spend waits:\n{logged}"
            );
        }

        if adopt_during_settle {
            let db2 = Db::open(&state_db).unwrap();
            let (rp2, ticker2) =
                session_with_offset(&mock.base, &db2, &state_db, Arc::new(AtomicI64::new(0)));
            let adopted = acquire_exec_pod(
                &db2,
                &rp2,
                &MockRegistry::resolving_to(DIGEST),
                &exec_args_with(&EXEC_3090),
                "exec-2",
                &WarmProbe {
                    reachable: &|_, _| true,
                    pause: Duration::ZERO,
                },
                &HashMap::new(),
                Duration::ZERO,
            )
            .unwrap();
            drop(ticker2);
            assert_eq!(adopted.pod_id, "pod-1");
            assert_eq!(mock.count("POST /v2/pods"), 1, "adopted the warm pod");
        }

        exec_signal_handler(&finalized, "exec-1", false, || {
            Ok((
                Db::open(&state_db)?,
                RunPod::with_base("key".into(), &mock.base)?,
            ))
        });

        mock.state.lock().unwrap().balance = Some(START_BALANCE - 1.75);
        release_tx.send(false).unwrap();
        worker.join().unwrap().unwrap();

        let db = Db::open(&state_db).unwrap();
        match (keep_warm, adopt_during_settle) {
            (true, false) => {
                assert_eq!(mock.count(DELETE_POD_1), 0, "kept-warm pod must stay live");
                assert_eq!(db.run_status("exec-1").unwrap().as_deref(), Some("warm"));
                assert_eq!(db.live_pods().unwrap().len(), 1);
            }
            (true, true) => {
                assert_eq!(
                    mock.count(DELETE_POD_1),
                    0,
                    "adopted pod of exec-2 must not be deleted"
                );
                assert_eq!(db.run_status("exec-1").unwrap().as_deref(), Some("done"));
                let live = db.live_pods().unwrap();
                assert_eq!(live.len(), 1);
                assert_eq!(live[0].status, "busy");
                assert_eq!(live[0].current_run.as_deref(), Some("exec-2"));
            }
            (false, _) => {
                assert_eq!(mock.count(DELETE_POD_1), 1, "deleted once by exec_on_pod");
                assert_eq!(db.run_status("exec-1").unwrap().as_deref(), Some("done"));
            }
        }
    }
}

/// POOT-1672 review (Finding 1, `run`): once `finish_run` has finalized the pod and status (`finished.is_ok()`),
/// `settle_finished_run` disarms both `run_signal_handler` and `RunGuard` *before* entering `settle_spend`:
/// 1. After `LocalFault` (`a.keep_pod == false`, `keep_pod == true`), neither a signal nor an unwind (`RunGuard`)
///    during `settle_spend` deletes the pod holding unpulled results or overwrites `'failed'` with `'cancelled'`.
/// 2. With `--keep-pod`, if a second `run` claims the idle pod during `settle_spend`, a signal on the first `run`
///    neither resets the second `run`'s busy pod to `'idle'` nor overwrites `'done'` with `'cancelled'`.
/// 3. A completed non-kept `run` keeps `'done'` when signalled during `settle_spend`.
#[test]
fn a_signal_or_unwind_while_run_settles_leaves_kept_pods_and_final_status() {
    #[derive(Clone, Copy)]
    enum Case {
        LocalFaultSignal,
        LocalFaultUnwind,
        KeepPodAdopted,
        CompletedDone,
    }

    for case in [
        Case::LocalFaultSignal,
        Case::LocalFaultUnwind,
        Case::KeepPodAdopted,
        Case::CompletedDone,
    ] {
        let dir = unique_temp_dir("run-settle-sig");
        let state_db = dir.join("state.db").to_string_lossy().into_owned();
        let mock = lagging_mock();
        let finalized = Arc::new(AtomicBool::new(false));
        let (pause_clock, entered_rx, release_tx) = PauseOnSettleSleep::pair();
        let flag_keep_pod = matches!(case, Case::KeepPodAdopted);

        let worker = {
            let (state_db, base) = (state_db.clone(), mock.base.clone());
            let finalized = Arc::clone(&finalized);
            let pause_clock = Arc::clone(&pause_clock);
            std::thread::spawn(move || {
                let db = Db::open(&state_db).unwrap();
                let offset = Arc::new(AtomicI64::new(-720));
                let (rp, ticker) = session_with_offset(&base, &db, &state_db, Arc::clone(&offset));
                let mut extra = vec![
                    "--gpu-types",
                    "NVIDIA GeForce RTX 3090",
                    "--min-cuda-version",
                    "12.0",
                ];
                if flag_keep_pod {
                    extra.push("--keep-pod");
                }
                let args = run_args(&extra);
                stored_sweep(
                    &db,
                    "run-1",
                    &args,
                    &named_models(&["m"]),
                    &live_owner(),
                    None,
                );
                let (pod_id, host, port) = provision(
                    &rp,
                    &args,
                    "ssh-ed25519 AAAA",
                    "run-1",
                    &db,
                    &SystemClock::start(),
                    Duration::ZERO,
                )
                .unwrap();
                db.set_pod("run-1", &pod_id, Some(&host), Some(port))
                    .unwrap();
                db.assign_pod(&pod_id, "run-1").unwrap();
                offset.store(0, Ordering::SeqCst);

                let mut guard = RunGuard {
                    state_db: state_db.clone(),
                    key: "key".into(),
                    base,
                    run_id: "run-1".into(),
                    keep_pod: args.keep_pod,
                    armed: true,
                };
                let outcome: Result<Outcome> = match case {
                    Case::LocalFaultSignal | Case::LocalFaultUnwind => {
                        Err(LocalFault("disk full".into()).into())
                    }
                    Case::KeepPodAdopted | Case::CompletedDone => Ok(Outcome::Done),
                };
                let keep_pod = keep_pod_after(&outcome, args.keep_pod);
                let status = if outcome.is_ok() { "done" } else { "failed" };
                let finished = finish_run(&db, &rp, "run-1", Some(&pod_id), keep_pod, status);
                settle_finished_run(finished, &finalized, &mut guard, &rp, ticker, &*pause_clock)
            })
        };

        entered_rx
            .recv_timeout(Duration::from_secs(10))
            .expect("entered settle_spend sleep");

        match case {
            Case::LocalFaultSignal => {
                run_signal_handler(&finalized, &state_db, "run-1", false, || {
                    RunPod::with_base("key".into(), &mock.base)
                });
                mock.state.lock().unwrap().balance = Some(START_BALANCE - 1.75);
                release_tx.send(false).unwrap();
                worker.join().unwrap().unwrap();

                let db = Db::open(&state_db).unwrap();
                assert_eq!(
                    mock.count(DELETE_POD_1),
                    0,
                    "LocalFault result-recovery pod must not be deleted on signal"
                );
                assert_eq!(db.run_status("run-1").unwrap().as_deref(), Some("failed"));
                let live = db.live_pods().unwrap();
                assert_eq!(live.len(), 1);
                assert_eq!(live[0].status, "idle");
            }
            Case::LocalFaultUnwind => {
                release_tx.send(true).unwrap();
                assert!(worker.join().is_err(), "simulated panic unwound");

                let db = Db::open(&state_db).unwrap();
                assert_eq!(
                    mock.count(DELETE_POD_1),
                    0,
                    "LocalFault result-recovery pod must not be deleted by RunGuard on unwind"
                );
                assert_eq!(db.run_status("run-1").unwrap().as_deref(), Some("failed"));
                assert_eq!(db.live_pods().unwrap().len(), 1);
            }
            Case::KeepPodAdopted => {
                let db2 = Db::open(&state_db).unwrap();
                let args = run_args(&[
                    "--gpu-types",
                    "NVIDIA GeForce RTX 3090",
                    "--min-cuda-version",
                    "12.0",
                ]);
                let owner = live_owner();
                stored_sweep(&db2, "run-2", &args, &named_models(&["m"]), &owner, None);
                let (rp2, ticker2) =
                    session_with_offset(&mock.base, &db2, &state_db, Arc::new(AtomicI64::new(0)));
                db2.claim_pod(
                    &PodClaim {
                        run_id: "run-2",
                        recorded: &owner,
                        owner: &owner,
                        pod_id: "pod-1",
                        endpoint: Some(("1.2.3.4", 40001)),
                        warm: None,
                    },
                    rp2.claim_admission(),
                )
                .unwrap()
                .unwrap();
                drop(ticker2);

                run_signal_handler(&finalized, &state_db, "run-1", true, || {
                    RunPod::with_base("key".into(), &mock.base)
                });
                mock.state.lock().unwrap().balance = Some(START_BALANCE - 1.75);
                release_tx.send(false).unwrap();
                worker.join().unwrap().unwrap();

                let db = Db::open(&state_db).unwrap();
                assert_eq!(db.run_status("run-1").unwrap().as_deref(), Some("done"));
                let live = db.live_pods().unwrap();
                assert_eq!(live.len(), 1);
                assert_eq!(live[0].status, "busy", "run-2's adopted pod must stay busy");
                assert_eq!(live[0].current_run.as_deref(), Some("run-2"));
            }
            Case::CompletedDone => {
                run_signal_handler(&finalized, &state_db, "run-1", false, || {
                    RunPod::with_base("key".into(), &mock.base)
                });
                mock.state.lock().unwrap().balance = Some(START_BALANCE - 1.75);
                release_tx.send(false).unwrap();
                worker.join().unwrap().unwrap();

                let db = Db::open(&state_db).unwrap();
                assert_eq!(mock.count(DELETE_POD_1), 1);
                assert_eq!(db.run_status("run-1").unwrap().as_deref(), Some("done"));
            }
        }
    }
}
