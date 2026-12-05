//! `reap` takes each orphan pod in its own transaction before deleting it (POOT-1732): a pod another process claims
//! after `reap_protection` was read is left alone, and a claim that arrives while the delete is at RunPod (or after a
//! delete was attempted) is refused.

use super::left_runs::DuringDelete;
use super::*;

/// Seed a pod left behind by a killed `exec` (`run_id`), which `reap`'s `finalize_stale_claims` aborts before its
/// orphan pass.
fn orphan_exec_pod(db: &Db, cloud: &FakePods, run_id: &str, pod_id: &str, intent: i64) {
    let owner = db.pod_owner_prefix().unwrap();
    let image = run_args(&[]).image;
    let mut run = exec_run(run_id);
    run.image = image.clone();
    db.create_run_with_owner(&run, Some(&dead_owner())).unwrap();
    db.create_pod_record(pod_id, "H100", "SECURE", Some(1.0), &image)
        .unwrap();
    db.set_pod_endpoint(pod_id, "1.2.3.4", 40022).unwrap();
    db.set_pod(run_id, pod_id, Some("1.2.3.4"), Some(40022))
        .unwrap();
    db.assign_pod(pod_id, run_id).unwrap();
    cloud.seed(pod_id, &owner.intent_name(intent), true);
}

fn reuse(db: &Db, cloud: &FakePods, pod_id: &str) -> Result<(Run, Option<(String, u16)>)> {
    resolve_run(
        db,
        cloud,
        &run_args(&["--reuse-pod", pod_id]),
        &named_models(&["m"]),
        "abc",
        Duration::ZERO,
    )
}

/// What the claimant has done with `pod-1` by the time `reap` reaches it.
#[derive(Debug, Clone, Copy)]
enum ClaimState {
    /// `run --reuse-pod pod-1` holds it as an active sweep.
    ActiveSweep,
    /// `run --reuse-pod pod-1` already finished with `--keep-pod`, releasing it to `idle`.
    ReleasedIdle,
}

/// POOT-1732 (acceptance): a claim that lands between `reap`'s protection read and the delete of that pod prevents
/// the delete. When the earlier orphan's delete is refused, nothing is deleted at all; when it succeeds, only the
/// unclaimed orphan is deleted. Mutations: skip `take_orphan_pod` in `delete_listed`; drop the unfinished-run check
/// or the `idle`-pod check in `take_orphan_pod`.
#[test]
fn an_orphan_claimed_between_the_protection_read_and_its_delete_is_not_reaped() {
    for state in [ClaimState::ActiveSweep, ClaimState::ReleasedIdle] {
        for refuse_first in [true, false] {
            let db = Db::open(":memory:").unwrap();
            let cloud = FakePods::default();
            orphan_exec_pod(&db, &cloud, "exec-0", "pod-0", 1);
            orphan_exec_pod(&db, &cloud, "exec-1", "pod-1", 2);
            if refuse_first {
                cloud.refuse_next_deletes.set(1);
            }
            let claimed_run = RefCell::new(None);
            let claims_second = || {
                if claimed_run.borrow().is_some() {
                    return;
                }
                let (run, endpoint) = reuse(&db, &cloud, "pod-1").unwrap();
                assert_eq!(run.pod_id.as_deref(), Some("pod-1"));
                assert!(endpoint.is_some());
                if matches!(state, ClaimState::ReleasedIdle) {
                    finish_run(&db, &cloud, &run.id, Some("pod-1"), true, "done").unwrap();
                }
                *claimed_run.borrow_mut() = Some(run.id);
            };
            let deleting = DuringDelete {
                pods: &cloud,
                happens: &claims_second,
            };

            let outcome = reap(&db, &deleting, false);

            let case = format!("{state:?}, refuse_first: {refuse_first}");
            let run_id = claimed_run.into_inner().expect("first delete ran");
            if refuse_first {
                let err = format!("{:#}", outcome.unwrap_err());
                assert!(
                    err.contains("pod-0") && !err.contains("pod-1"),
                    "{case}: {err}"
                );
                assert!(
                    cloud.deleted.borrow().is_empty(),
                    "{case}: deleted {:?}",
                    cloud.deleted.borrow()
                );
                assert_eq!(cloud.ids(), ["pod-0", "pod-1"], "{case}");
            } else {
                assert_eq!(outcome.unwrap(), 1, "{case}");
                assert_eq!(*cloud.deleted.borrow(), ["pod-0"], "{case}");
                assert_eq!(cloud.ids(), ["pod-1"], "{case}");
            }
            let record = db.pod_record("pod-1").unwrap().unwrap();
            match state {
                ClaimState::ActiveSweep => {
                    assert_eq!(record.status, "busy", "{case}");
                    assert_eq!(
                        record.current_run.as_deref(),
                        Some(run_id.as_str()),
                        "{case}"
                    );
                    assert_eq!(
                        db.pod_id_for_run(&run_id).unwrap().as_deref(),
                        Some("pod-1"),
                        "{case}"
                    );
                }
                ClaimState::ReleasedIdle => {
                    assert_eq!(record.status, "idle", "{case}");
                    assert_eq!(record.current_run, None, "{case}");
                }
            }
        }
    }
}

/// Once `reap` has taken a pod to delete it (normal or forced), a claim that arrives while the delete is at RunPod is
/// refused, and the pod is deleted. Mutations: omit `fence_pod_reaping` in `take_orphan_pod` or on the `force` path;
/// omit `'reaping'` from `Db::claim_pod`.
#[test]
fn a_claim_during_an_orphan_reap_delete_is_refused() {
    for force in [false, true] {
        let db = Db::open(":memory:").unwrap();
        let cloud = FakePods::default();
        orphan_exec_pod(&db, &cloud, "exec-1", "pod-1", 1);
        let refused_msg = RefCell::new(None);
        let claims = || {
            let err = reuse(&db, &cloud, "pod-1").unwrap_err();
            assert!(err.downcast_ref::<Unrecoverable>().is_some(), "{err:#}");
            *refused_msg.borrow_mut() = Some(format!("{err:#}"));
        };
        let deleting = DuringDelete {
            pods: &cloud,
            happens: &claims,
        };

        assert_eq!(reap(&db, &deleting, force).unwrap(), 1, "force: {force}");

        let msg = refused_msg.into_inner().expect("delete ran");
        assert!(msg.contains("changed meanwhile"), "force: {force}: {msg}");
        assert_eq!(*cloud.deleted.borrow(), ["pod-1"], "force: {force}");
        assert_eq!(pod_status(&db, "pod-1"), "terminated", "force: {force}");
    }
}

/// A delete RunPod refuses leaves the pod record live (`reaping`, not `terminated`), still fenced against reuse since
/// the delete was already sent, and the next `reap` retries and deletes it. Mutations: record `'terminated'` before
/// the delete confirms; protect `'reaping'` in `reap_protection` or `take_orphan_pod`.
#[test]
fn a_refused_orphan_reap_delete_keeps_the_pod_live_and_fenced_for_retry() {
    let db = Db::open(":memory:").unwrap();
    let cloud = FakePods::refusing_deletes();
    orphan_exec_pod(&db, &cloud, "exec-1", "pod-1", 1);

    let err = format!("{:#}", reap(&db, &cloud, false).unwrap_err());
    assert!(err.contains("pod-1"), "{err}");
    assert_eq!(db.live_pods().unwrap().len(), 1, "still recorded live");
    assert_eq!(pod_status(&db, "pod-1"), "reaping");

    let reuse_err = format!("{:#}", reuse(&db, &cloud, "pod-1").unwrap_err());
    assert!(reuse_err.contains("changed meanwhile"), "{reuse_err}");

    cloud.refuse_delete.set(false);
    assert_eq!(reap(&db, &cloud, false).unwrap(), 1);
    assert_eq!(*cloud.deleted.borrow(), ["pod-1"]);
    assert_eq!(pod_status(&db, "pod-1"), "terminated");
    assert!(db.live_pods().unwrap().is_empty());
}
