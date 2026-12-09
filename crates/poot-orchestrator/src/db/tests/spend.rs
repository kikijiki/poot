//! The ledger's accrual math (`PodHold`), with a synthetic timeline: what one holder span bills, when it
//! stops, and why the container-disk term is what SC-018's end-to-end match turns on (R2-F4).

use super::super::spend::{DISK_USD_PER_GB_HR, LEDGER_MATCH_TOLERANCE_USD, PodHold};
use super::super::{Db, JobKind, JobState, NewIntent, PoolJob};
use crate::runpod::{BillingBalance, BillingMode};

/// Record `plan`'s baseline and a done job at `at`.
fn drained_plan(db: &Db, plan: &str, at: i64) {
    let baseline = BillingBalance {
        amount: 25.0,
        mode: BillingMode::Prepaid,
    };
    db.insert_budget(plan, 5.0, 2.0, at, Some((&baseline, at)))
        .unwrap();
    db.insert_job(&job(plan, JobState::Done, at)).unwrap();
}

/// Commit one create intent for `plan` at `at`; `created` rents `pod`, `open` leaves the outcome unknown.
fn intent(db: &Db, plan: &str, at: i64, state: &str) -> i64 {
    let id = db
        .insert_intent(
            &NewIntent {
                plan_id: plan,
                class: "class",
                gpu: "gpu",
                cloud: "COMMUNITY",
                rate: 3.6,
                expires_at: at + 3600,
            },
            at,
        )
        .unwrap();
    if state == "created" {
        db.intent_created(id, &format!("pod-{plan}"), 3.6, at)
            .unwrap();
    }
    id
}

/// A plan job `id` in `state`: the minimum a `jobs` row needs for the drain query.
fn job(plan: &str, state: JobState, created_at: i64) -> PoolJob {
    PoolJob {
        id: format!("{plan}-1"),
        plan_id: plan.to_string(),
        kind: JobKind::Exec,
        class_id: "class".to_string(),
        state,
        budget_usd: 5.0,
        max_burn_usd_per_hour: 2.0,
        max_price_per_hour: None,
        est_s: 60,
        budget_s: 60,
        give_up_at: None,
        payload_json: "{}".to_string(),
        pod_id: None,
        lease_token: None,
        exit_code: None,
        reason: None,
        created_at,
        updated_at: created_at,
        started_at: None,
        ended_at: None,
        model: None,
        set_id: None,
        host_identity: None,
        repeats: 1,
        repeats_gathered: 0,
        attempts_charged: 0,
        retry_after: None,
    }
}

/// POOT-1739: the scheduler's drain candidates are plans whose every job ended, that hold nothing (no open
/// create, no live holder span), have a baseline, and whose settlement has not been concluded. A plan the
/// client's `run` settled carries the conclusion, so the scheduler never settles it again - and that conclusion
/// is scoped to its own plan.
///
/// Mutations shown RED and restored GREEN on POOT-1739:
/// - drop the open-create clause -> `assertion left == right failed: only plans with nothing outstanding are
///   candidates / left: ["plan-a", "plan-c", "plan-e"] / right: ["plan-a", "plan-e"]`;
/// - scope the conclusion by prefix (`m.key LIKE ?1 || '%'`) -> `assertion left == right failed: plan-a's
///   conclusion must not suppress plan-e / left: [] / right: ["plan-e"]`.
#[test]
fn a_concluded_settlement_is_not_a_scheduler_drain_candidate() {
    let db = Db::open(":memory:").unwrap();
    drained_plan(&db, "plan-a", 100);
    assert_eq!(db.drained_plans().unwrap(), ["plan-a".to_string()]);

    // A plan with a job still running is not drained.
    db.insert_budget("plan-b", 5.0, 2.0, 100, None).unwrap();
    db.insert_job(&job("plan-b", JobState::Running, 100))
        .unwrap();
    assert!(
        !db.drained_plans().unwrap().contains(&"plan-b".to_string()),
        "a running job is not drained"
    );

    // A drained plan with an unresolved create is not a candidate: its pod's spend would land after the
    // conclusion.
    drained_plan(&db, "plan-c", 100);
    intent(&db, "plan-c", 100, "open");

    // A drained plan whose pod is still live (an open holder span) is not a candidate either. Dropping this
    // clause settles a plan while its idle pod still bills; scenario sd catches that end to end.
    drained_plan(&db, "plan-d", 100);
    intent(&db, "plan-d", 100, "created");

    // A second drained plan with nothing outstanding stays a candidate when plan-a concludes.
    drained_plan(&db, "plan-e", 200);
    assert_eq!(
        db.drained_plans().unwrap(),
        ["plan-a".to_string(), "plan-e".to_string()],
        "only plans with nothing outstanding are candidates"
    );

    // Two conclusions of the same plan are the documented first-wins no-op, and the key is per plan.
    db.conclude_spend_settlement("plan-a", 200).unwrap();
    db.conclude_spend_settlement("plan-a", 300).unwrap();
    assert!(db.spend_settlement_concluded("plan-a").unwrap());
    assert!(!db.spend_settlement_concluded("plan-e").unwrap());
    assert_eq!(
        db.drained_plans().unwrap(),
        ["plan-e".to_string()],
        "plan-a's conclusion must not suppress plan-e"
    );
}

/// A holder span that opened at `held_from` and is still open, on a pod of `disk_gb` container disk billing
/// `price_per_hr` an hour.
fn live_hold(held_from: i64, price_per_hr: f64, disk_gb: u32) -> PodHold {
    PodHold {
        pod_id: "pod-1".to_string(),
        run_id: "run-1".to_string(),
        price_per_hr,
        held_from,
        held_until: None,
        deleted_at: None,
        expires_at: held_from + 12 * 3600,
        disk_gb,
    }
}

/// The accrual the guard's ledger computes for a holder span: compute plus container disk over the span it
/// actually held, evaluated at `now` and clipped by `since`. The container-disk term alone over one hour of a
/// 500 GB pod clears SC-018's one-cent-per-pod match tolerance, which is why skipping it in
/// `PodHold::accrued_since` turns scenario h's end-to-end ledger match red.
#[test]
fn the_ledger_accrues_compute_and_container_disk_over_the_held_span() {
    let held_from = 1_765_000_000;
    let hour = live_hold(held_from, 0.22, 500);

    let compute = 0.22 * 3600.0 / 3600.0;
    let disk = f64::from(500) * DISK_USD_PER_GB_HR * 3600.0 / 3600.0;
    let billed = hour.accrued(held_from + 3600);
    assert!(
        (billed - (compute + disk)).abs() < 1e-9,
        "one hour bills compute + disk: {billed} vs {}",
        compute + disk
    );
    assert!(
        disk > LEDGER_MATCH_TOLERANCE_USD,
        "the disk term over one hour ({disk}) must exceed the one-cent-per-pod match tolerance \
         ({LEDGER_MATCH_TOLERANCE_USD}) for the end-to-end match to be able to fail"
    );

    // A span accrues for the time it was held, not from the beginning of time: `since` clips it.
    assert!(
        (hour.accrued_since(held_from + 1800, held_from + 3600) - (compute + disk) / 2.0).abs()
            < 1e-9,
        "half the span after `since`"
    );
    // The baseline (`since`) clips the beginning: only `[since, now]` bills, and nothing bills before the
    // span opened at all when the baseline is past it.
    assert!(
        (hour.accrued_since(held_from + 7200, held_from + 10_800) - (compute + disk)).abs() < 1e-9,
        "only [since, now] bills"
    );
    assert_eq!(hour.accrued_since(held_from + 7200, held_from + 3600), 0.0);

    // A pod without container disk bills compute only (and a 40 GB pod's disk over an hour stays under the
    // tolerance: the scenario that proves it end to end must make the pod live longer or be bigger).
    let no_disk = live_hold(held_from, 0.22, 0);
    assert!((no_disk.accrued(held_from + 3600) - 0.22).abs() < 1e-9);
    let small = live_hold(held_from, 0.0, 40);
    assert!(
        small.accrued(held_from + 3600) < LEDGER_MATCH_TOLERANCE_USD,
        "40 GB over an hour is under the tolerance: a scenario proving the term needs a bigger or longer pod"
    );
}

/// A span stops accruing at the earliest bound it has: its deletion, the end of the holder's span, or `now`
/// while the pod is still live - never past the pod's limit.
#[test]
fn a_span_stops_accruing_at_the_earliest_of_its_bounds() {
    let held_from = 1_765_000_000;
    let rate = 0.22 + f64::from(500) * DISK_USD_PER_GB_HR;

    // Still live: accrues to `now`, and not one second past it however far `now` is asked beyond.
    let live = live_hold(held_from, 0.22, 500);
    assert!((live.accrued(held_from + 600) - rate * 600.0 / 3600.0).abs() < 1e-9);

    // Deleted: the span ends at the delete, whatever `now` is afterwards.
    let mut gone = live_hold(held_from, 0.22, 500);
    gone.deleted_at = Some(held_from + 600);
    assert!((gone.accrued(held_from + 3600) - rate * 600.0 / 3600.0).abs() < 1e-9);

    // A closed holder span (a lease took the pod over) ends at its `held_until`.
    let mut handed_over = live_hold(held_from, 0.22, 500);
    handed_over.held_until = Some(held_from + 1200);
    assert!((handed_over.accrued(held_from + 3600) - rate * 1200.0 / 3600.0).abs() < 1e-9);
    handed_over.deleted_at = Some(held_from + 600);
    assert!(
        (handed_over.accrued(held_from + 3600) - rate * 600.0 / 3600.0).abs() < 1e-9,
        "the delete cuts the handed-over span short"
    );
}
