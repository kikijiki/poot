//! A pod's limit is the pod's own (POOT-1717): what a claim of a left-over pod does to it, through the real
//! [`SpendGuard`] against the Runpod mock.

use super::*;
use crate::db::{ClaimRefused, HaltKind};
use crate::runpod::RunPod;
use crate::runpod::mock::Mock;
use std::rc::Rc;

pub(super) const HOUR: i64 = 3600;
const GPU: &str = "NVIDIA GeForce RTX 3090";
const DELETE_POD_1: &str = "DELETE /v2/pods/pod-1";

/// The arguments of an `exec` that rents or adopts a 3090 (0.22 per hour in the mock).
const EXEC: [&str; 6] = [
    "--cmd",
    "true",
    "--min-cuda-version",
    "12.0",
    "--gpu-types",
    GPU,
];

/// One state database and one Runpod account.
pub(super) struct Account {
    pub(super) mock: Mock,
    pub(super) db: Db,
}

impl Account {
    pub(super) fn new() -> Account {
        let mock = Mock::start();
        mock.state.lock().unwrap().rented = Some(Vec::new());
        Account {
            mock,
            db: Db::open(":memory:").unwrap(),
        }
    }

    /// The guard of a plan that holds a pod for `hours`, and the clock it reads: seconds from the real one.
    pub(super) fn plan(&self, hours: f64, budget_usd: f64) -> (SpendGuard<'_>, Rc<Cell<i64>>) {
        let offset = Rc::new(Cell::new(0));
        let reads = Rc::clone(&offset);
        let guard = SpendGuard::new(
            RunPod::with_base("key".into(), self.mock.base.clone()).unwrap(),
            &self.db,
            SpendPolicy {
                budget_usd,
                max_burn_usd_per_hour: 5.0,
                max_pod_age: Duration::from_secs_f64(hours * 3600.0),
            },
            SpendLimits::STANDARD,
            move || now_secs() + reads.get(),
        );
        (guard, offset)
    }

    /// `exec-1` rented `pod-1` `ago` seconds ago, as a plan that holds a pod for `hours`; it has ended and keeps
    /// the pod warm for 20 minutes more.
    pub(super) fn warm_pod(&self, hours: f64, ago: i64) {
        let (creator, offset) = self.plan(hours, 100.0);
        offset.set(-ago);
        let pod = exec_on_a_pod(&self.db, &creator, "exec-1");
        assert_eq!(pod.pod_id, "pod-1");
        self.db.set_warm("exec-1", &iso_in_minutes(20)).unwrap();
        self.db.set_exec_owner("exec-1", &dead_owner()).unwrap();
    }

    pub(super) fn deletes(&self) -> usize {
        self.mock.count(DELETE_POD_1)
    }
}

/// `exec` `run_id` up to the point where it has its pod, adopted or rented, every ssh probe answering.
pub(super) fn exec_on_a_pod(db: &Db, guard: &SpendGuard<'_>, run_id: &str) -> ExecPod {
    acquire_exec_pod(
        db,
        guard,
        &MockRegistry::resolving_to(DIGEST),
        &exec_args_with(&EXEC),
        run_id,
        &WarmProbe {
            reachable: &|_, _| true,
            pause: Duration::ZERO,
        },
        &HashMap::new(),
        Duration::ZERO,
    )
    .unwrap()
}

/// An `exec` that holds a pod for an hour adopts one rented two hours ago by a plan that holds it for two and a
/// half: its first tick leaves the pod, which it keeps for a whole hour from the claim, past its creator's
/// limit, and no longer. Mutations: judge a pod by the ticking plan's age (the first tick deletes it); leave the
/// creator's limit on a claimed pod (deleted at the second assertion).
#[test]
fn a_short_exec_that_adopts_an_older_pod_keeps_it_for_its_own_time() {
    let account = Account::new();
    account.warm_pod(2.5, 2 * HOUR);
    let (adopter, offset) = account.plan(1.0, 100.0);

    assert_eq!(
        exec_on_a_pod(&account.db, &adopter, "exec-2").pod_id,
        "pod-1"
    );
    adopter.tick().unwrap();
    assert_eq!(account.deletes(), 0, "at the claim");

    offset.set(HOUR - 60);
    adopter.tick().unwrap();
    assert_eq!(
        account.deletes(),
        0,
        "past the creator's limit, inside the adopter's hour"
    );

    offset.set(HOUR + 60);
    adopter.tick().unwrap();
    assert_eq!(account.deletes(), 1, "past the adopter's hour");
}

/// What a run of the plan of `guard` is told when it claims `pod-1`.
pub(super) fn claim_pod_1(
    db: &Db,
    guard: &SpendGuard<'_>,
) -> std::result::Result<(), ClaimRefused> {
    let owner = ExecOwner::current().unwrap();
    db.create_run_with_owner(&exec_run("exec-2"), Some(&owner))
        .unwrap();
    let claim = PodClaim {
        run_id: "exec-2",
        recorded: &owner,
        owner: &owner,
        pod_id: "pod-1",
        endpoint: Some(("1.2.3.4", 40001)),
        warm: None,
    };
    db.claim_pod(&claim, guard.claim_admission())
        .unwrap()
        .map(drop)
}

/// When `pod-1` may live to, as the ledger has it.
pub(super) fn limit_of_pod_1(db: &Db) -> i64 {
    db.spend_live_pods().unwrap()[0].expires_at
}

/// The claim of a plan that holds a pod for `hours` with `budget_usd`, on a pod with half an hour left, after
/// `arrange`: refused, with the warm row and the pod's limit as they were.
fn refused_extension(hours: f64, budget_usd: f64, arrange: impl FnOnce(&Account)) -> SpendRefusal {
    let account = Account::new();
    account.warm_pod(1.5, HOUR);
    let limit = limit_of_pod_1(&account.db);
    arrange(&account);
    let (claimant, _) = account.plan(hours, budget_usd);

    let refused = claim_pod_1(&account.db, &claimant).unwrap_err();

    assert_eq!(limit_of_pod_1(&account.db), limit);
    assert_eq!(
        account.db.run_status("exec-1").unwrap().as_deref(),
        Some("warm")
    );
    assert_eq!(account.db.pod_id_for_run("exec-2").unwrap(), None);
    match refused {
        ClaimRefused::Spend(refusal) => refusal,
        other => panic!("not a spend refusal: {other}"),
    }
}

/// A claim that gives a pod more time is refused under a latched halt. Mutation: drop the halt check of
/// `admit_claim`.
#[test]
fn a_claim_that_extends_a_pod_is_refused_under_a_halt() {
    let refusal = refused_extension(3.0, 100.0, |account| {
        account
            .db
            .latch_halt(HaltKind::Drain, "a human said so", now_secs())
            .unwrap();
    });
    assert!(
        matches!(
            refusal,
            SpendRefusal::Halted {
                kind: HaltKind::Drain,
                ..
            }
        ),
        "{refusal}"
    );
}

/// The claiming plan's budget must cover the pod over the time it takes it for: three hours at 0.22 are 0.66.
/// Mutation: drop the budget check of `admit_claim`.
#[test]
fn a_claim_that_extends_a_pod_past_the_plans_budget_is_refused() {
    let refusal = refused_extension(3.0, 0.65, |_| {});
    assert!(
        matches!(refusal, SpendRefusal::OverBudget { pod, .. } if (pod - 0.66).abs() < 1e-9),
        "{refusal}"
    );
}

/// The balance must keep the reserve with the pod counted to its new limit: 0.66 for three hours, against 1.11 of
/// reserve, leaves 1.70 short; counted to its old limit (0.11) it would pass. Mutation: pass no added commitment
/// to the reserve check of `admit_claim`.
#[test]
fn a_claim_that_extends_a_pod_below_the_reserve_is_refused() {
    let refusal = refused_extension(3.0, 100.0, |account| {
        account.mock.state.lock().unwrap().balance = Some(1.70);
    });
    let SpendRefusal::BelowReserve { committed, .. } = refusal else {
        panic!("{refusal}");
    };
    assert!((committed - 0.66).abs() < 0.001, "{committed}");
}

/// A balance that cannot be read refuses the extension.
#[test]
fn a_claim_that_extends_a_pod_is_refused_without_a_balance() {
    let refusal = refused_extension(3.0, 100.0, |account| {
        account.mock.state.lock().unwrap().balance = None;
    });
    assert!(
        matches!(refusal, SpendRefusal::BalanceUnreadable(_)),
        "{refusal}"
    );
}

/// A claim that needs no more time than the pod has spends nothing new, so neither a halt that leaves running pods
/// alone nor an empty budget refuses it. Mutation: run the spend checks before the "needs no more time" return of
/// `admit_claim`.
#[test]
fn a_claim_within_a_pods_limit_spends_nothing_new() {
    let account = Account::new();
    account.warm_pod(1.5, HOUR);
    let limit = limit_of_pod_1(&account.db);
    account
        .db
        .latch_halt(HaltKind::Drain, "a human said so", now_secs())
        .unwrap();
    let (claimant, _) = account.plan(0.25, 0.01);

    assert_eq!(claim_pod_1(&account.db, &claimant), Ok(()));
    assert_eq!(limit_of_pod_1(&account.db), limit);
}

/// A pod past its limit is due to be deleted: no claim gives it new time. Mutation: drop the limit check of
/// `admit_claim` and the claim goes through.
#[test]
fn a_pod_past_its_limit_is_not_claimed() {
    let account = Account::new();
    account.warm_pod(1.0, 2 * HOUR);
    let (claimant, _) = account.plan(3.0, 100.0);

    assert_eq!(
        claim_pod_1(&account.db, &claimant),
        Err(ClaimRefused::PastLimit)
    );
    claimant.tick().unwrap();
    assert_eq!(account.deletes(), 1);
}

/// A claim never shortens a pod's time: after an `exec` of one hour adopted a twelve hour pod, a third plan's tick
/// leaves it three hours later. Mutation: record the claimant's end even when it is the earlier one.
#[test]
fn a_claim_never_shortens_a_pods_limit() {
    let account = Account::new();
    account.warm_pod(12.0, HOUR);
    let (adopter, _) = account.plan(1.0, 100.0);
    assert_eq!(
        exec_on_a_pod(&account.db, &adopter, "exec-2").pod_id,
        "pod-1"
    );

    let (other, offset) = account.plan(1.0, 100.0);
    offset.set(3 * HOUR);
    other.tick().unwrap();

    assert_eq!(account.deletes(), 0);
}

/// `run --reuse-pod` takes the pod for the sweep's own time: the pod of a plan whose limit is half an hour away is
/// still there two hours later, in the middle of a sweep that holds it for three. Mutation: claim in `resolve_run`
/// with an admission that records nothing.
#[test]
fn a_sweep_that_reuses_a_pod_keeps_it_for_its_own_time() {
    let account = Account::new();
    account.warm_pod(1.5, HOUR);
    let (sweep, offset) = account.plan(3.0, 100.0);

    let (run, endpoint) = resolve_run(
        &account.db,
        &sweep,
        &run_args(&["--reuse-pod", "pod-1"]),
        &named_models(&["m"]),
        "abc",
        Duration::ZERO,
    )
    .unwrap();
    assert!(endpoint.is_some());
    assert_eq!(run.pod_id.as_deref(), Some("pod-1"));

    offset.set(2 * HOUR);
    sweep.tick().unwrap();
    assert_eq!(account.deletes(), 0);
}

/// POOT-1720 (acceptance 1): a pod taken over from another run is booked to the run that holds it over the span it
/// holds it. After a 0.66 USD claim under a 0.70 USD budget uses the pod for 2.8 h (0.616 USD) and loses it, a
/// replacement create (0.66 USD, 1.276 USD in all) is refused with `OverBudget` and no second pod is rented; the
/// creator's budget is charged only up to the handover (1 h = 0.22 USD), not for the claimant's 2.8 h.
#[test]
fn a_claimed_pods_spend_counts_against_the_claimants_replacement_create() {
    let account = Account::new();
    let (creator, creator_offset) = account.plan(1.5, 0.90);
    creator_offset.set(-HOUR);
    assert_eq!(
        exec_on_a_pod(&account.db, &creator, "exec-1").pod_id,
        "pod-1"
    );
    account.db.set_warm("exec-1", &iso_in_minutes(20)).unwrap();
    account.db.set_exec_owner("exec-1", &dead_owner()).unwrap();

    let args = run_args_3090(&["--reuse-pod", "pod-1"]);
    let (sweep, offset) = account.plan(3.0, 0.70);

    let (run, endpoint) = resolve_run(
        &account.db,
        &sweep,
        &args,
        &named_models(&["m"]),
        "abc",
        Duration::ZERO,
    )
    .unwrap();
    assert!(endpoint.is_some());
    assert_eq!(run.pod_id.as_deref(), Some("pod-1"));

    offset.set(10_080); // 2.8 h at 0.22/h = 0.616 USD
    terminate_recorded_pod(&account.db, &sweep, "pod-1").unwrap();
    account.db.clear_run_pod(&run.id).unwrap();

    let err = provision(
        &sweep,
        &run_args_3090(&[]),
        "ssh-ed25519 AAAA",
        &run.id,
        &account.db,
        &SystemClock::start(),
        Duration::ZERO,
    )
    .expect_err("replacement create past the claimant's 0.70 USD budget must be refused");
    assert!(err.downcast_ref::<Unrecoverable>().is_some(), "{err:#}");
    let text = format!("{err:#}");
    assert!(
        text.contains(
            "plan budget 0.70 USD would be exceeded: spent 0.62 + committed 0.00 + this pod 0.66"
        ),
        "{text}"
    );
    assert_eq!(
        account.mock.count("POST /v2/pods"),
        1,
        "only the original pod was ever created"
    );

    // Creator held pod-1 only over [-1 h, 0] (0.22 USD); a 0.66 USD create fits inside its 0.90 USD budget
    // (0.22 + 0.66 = 0.88 <= 0.90), whereas charging the claimant's 2.8 h to the creator (0.836 + 0.66 = 1.496)
    // would wrongly refuse it.
    let (creator_followup, followup_offset) = account.plan(3.0, 0.90);
    followup_offset.set(10_080);
    let (creator_pod, _, _) = provision(
        &creator_followup,
        &run_args_3090(&[]),
        "ssh-ed25519 AAAA",
        "exec-1",
        &account.db,
        &SystemClock::start(),
        Duration::ZERO,
    )
    .unwrap();
    assert_eq!(creator_pod, "pod-2");
}

/// POOT-1720 (acceptance 2): `settle` after a claim and a replacement counts the claimed pod over the claimant's
/// holder span plus the replacement pod, from the balance baseline at the claim, without latching a false
/// `mismatch` halt whether the claimed pod's charge posts before the replacement create, after it, or during
/// `settle`'s late-posting window.
#[test]
fn settle_after_a_claim_and_a_replacement_latches_no_false_mismatch() {
    #[derive(Clone, Copy, Debug)]
    enum Posting {
        /// Claimed pod's charge mostly posts after the replacement create (`0.15` before, `0.84` after).
        AfterReplacement,
        /// Claimed pod's full `0.55` USD posts before the replacement create (`9.45` at create, `9.01` at end).
        BeforeReplacement,
        /// Final billing step posts 60 s into `settle`'s polling window.
        LateStepInSettle,
    }

    for posting in [
        Posting::AfterReplacement,
        Posting::BeforeReplacement,
        Posting::LateStepInSettle,
    ] {
        let account = Account::new();
        // Creator rented pod-1 1 h ago (0.22 USD already posted before the claimant starts: balance is 10.00 now).
        account.warm_pod(1.5, HOUR);
        let args = run_args_3090(&["--reuse-pod", "pod-1"]);
        let (sweep, offset) = account.plan(3.0, 2.00);

        let (run, _) = resolve_run(
            &account.db,
            &sweep,
            &args,
            &named_models(&["m"]),
            "abc",
            Duration::ZERO,
        )
        .unwrap();

        // Claimant runs pod-1 for 2.5 h (0.55 USD), then pod-1 dies and pod-2 is rented.
        offset.set(9_000);
        terminate_recorded_pod(&account.db, &sweep, "pod-1").unwrap();
        account.db.clear_run_pod(&run.id).unwrap();
        account.mock.state.lock().unwrap().balance = Some(match posting {
            Posting::AfterReplacement | Posting::LateStepInSettle => 10.0 - 0.15,
            Posting::BeforeReplacement => 10.0 - 0.55,
        });

        let (replacement, _, _) = provision(
            &sweep,
            &run_args_3090(&[]),
            "ssh-ed25519 AAAA",
            &run.id,
            &account.db,
            &SystemClock::start(),
            Duration::ZERO,
        )
        .unwrap();
        assert_eq!(replacement, "pod-2", "{posting:?}");

        // Replacement pod-2 runs for 2.0 h (0.44 USD; total claimant spend = 0.55 + 0.44 = 0.99 USD).
        offset.set(9_000 + 2 * HOUR);
        terminate_recorded_pod(&account.db, &sweep, &replacement).unwrap();
        let clock = FakeClock::default();
        match posting {
            Posting::AfterReplacement | Posting::BeforeReplacement => {
                account.mock.state.lock().unwrap().balance = Some(10.0 - 0.99);
            }
            Posting::LateStepInSettle => {
                let polls = std::sync::Arc::new(std::sync::atomic::AtomicU32::new(0));
                let seen = std::sync::Arc::clone(&polls);
                account.mock.state.lock().unwrap().on_balance = Some(Box::new(move || {
                    let n = seen.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    Some(if n < 4 { 10.0 - 0.55 } else { 10.0 - 0.99 })
                }));
            }
        }

        let (delta, ledger) = sweep.settle(&clock).unwrap();
        assert!(
            account.db.spend_halt().unwrap().is_none(),
            "{posting:?}: settle must not latch a false mismatch halt: {:?}",
            account.db.spend_halt().unwrap()
        );
        assert!((delta - 0.99).abs() < 1e-4, "{posting:?}: delta={delta}");
        assert!((ledger - 0.99).abs() < 1e-4, "{posting:?}: ledger={ledger}");
    }
}

/// Multi-hop holder spans partition a pod's lifetime with no gap or overlap, `settle` on a claim-only run settles
/// against the claimant's span (and latches a real overspend), and `ledger.expires_at` is stored as an explicit
/// integer column rather than reconstructed from `liability / rate`.
#[test]
fn multi_hop_holder_spans_partition_pod_lifetime_and_store_explicit_limit() {
    let dir = unique_temp_dir("multi-hop-holders");
    let db_path = dir.join("state.db");
    let mock = Mock::start();
    mock.state.lock().unwrap().rented = Some(Vec::new());
    let account = Account {
        mock,
        db: Db::open(db_path.to_str().unwrap()).unwrap(),
    };
    // 1. Creator rents pod-1 at -3 h with a 4 h limit.
    account.warm_pod(4.0, 3 * HOUR);

    // 2. Adopter exec-2 claims pod-1 at -2 h (within the 4 h limit: until = -1 h <= +1 h).
    let (adopter_a, offset_a) = account.plan(1.0, 1.00);
    offset_a.set(-2 * HOUR);
    assert_eq!(
        exec_on_a_pod(&account.db, &adopter_a, "exec-2").pod_id,
        "pod-1"
    );
    account.db.set_warm("exec-2", &iso_in_minutes(20)).unwrap();
    account.db.set_exec_owner("exec-2", &dead_owner()).unwrap();

    // 3. Adopter exec-3 claims pod-1 at -1 h and extends its limit to +2 h (3 h from -1 h).
    let (adopter_b, offset_b) = account.plan(3.0, 2.00);
    offset_b.set(-HOUR);
    account.mock.state.lock().unwrap().balance = Some(10.0);
    assert_eq!(
        exec_on_a_pod(&account.db, &adopter_b, "exec-3").pod_id,
        "pod-1"
    );

    // Explicit `expires_at` column exists on `ledger` (no `liability` column on `create_intents`) and matches
    // `spend_live_pods`.
    let live = &account.db.spend_live_pods().unwrap()[0];
    assert_eq!(live.holder, "exec-3");
    let raw = rusqlite::Connection::open(&db_path).unwrap();
    let stored_limit: i64 = raw
        .query_row(
            "SELECT expires_at FROM ledger WHERE pod_id = 'pod-1'",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(stored_limit, live.expires_at);
    let has_liability: bool = raw
        .query_row(
            "SELECT EXISTS (SELECT 1 FROM pragma_table_info('create_intents') WHERE name = 'liability')",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert!(!has_liability, "liability column must be gone");

    // 4. exec-3 runs pod-1 for 2 h (from -1 h to +1 h = 0.44 USD) and deletes it with no replacement.
    offset_b.set(HOUR);
    terminate_recorded_pod(&account.db, &adopter_b, "pod-1").unwrap();

    let holds = account.db.spend_holds(None, None).unwrap();
    assert_eq!(holds.len(), 3);
    assert_eq!(
        holds.iter().map(|h| h.run_id.as_str()).collect::<Vec<_>>(),
        ["exec-1", "exec-2", "exec-3"]
    );
    assert_eq!(holds[0].held_until, Some(holds[1].held_from));
    assert_eq!(holds[1].held_until, Some(holds[2].held_from));
    assert_eq!(holds[2].held_until, None);
    let total_secs: i64 = [
        holds[0].held_until.unwrap() - holds[0].held_from,
        holds[1].held_until.unwrap() - holds[1].held_from,
        holds[2].deleted_at.unwrap() - holds[2].held_from,
    ]
    .into_iter()
    .sum();
    assert!(
        (total_secs - 4 * HOUR).abs() <= 2,
        "total_secs={total_secs}"
    );

    // Claim-only settle: matches 0.44 USD cleanly, then latches Mismatch on an unaccounted balance drop.
    account.mock.state.lock().unwrap().balance = Some(10.0 - 0.44);
    let (delta, ledger) = adopter_b.settle(&FakeClock::default()).unwrap();
    assert!(account.db.spend_halt().unwrap().is_none());
    assert!((delta - 0.44).abs() < 1e-3, "delta={delta}");
    assert!((ledger - 0.44).abs() < 1e-3, "ledger={ledger}");

    account.mock.state.lock().unwrap().balance = Some(10.0 - 2.00);
    adopter_b.settle(&FakeClock::default()).unwrap();
    assert_eq!(
        account.db.spend_halt().unwrap().unwrap().kind,
        HaltKind::Mismatch
    );
}
