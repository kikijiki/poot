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
            SpendRefusal::Halted(ref halts) if halts.iter().any(|h| h.kind == HaltKind::Drain)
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

/// The balance must keep the reserve with the pod counted to its new limit: 0.66 for three hours, against ~1.04 of
/// reserve (1.00 margin + 10 min gather at 0.22/h), leaves 1.65 short; counted to its old limit (0.11) it would
/// pass. Mutation: pass no added commitment to the reserve check of `admit_claim`.
#[test]
fn a_claim_that_extends_a_pod_below_the_reserve_is_refused() {
    let refusal = refused_extension(3.0, 100.0, |account| {
        account.mock.state.lock().unwrap().balance = Some(1.65);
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

/// POOT-1719: an idle kept-warm pod stays attributed to its last open `pod_holders` holder until claimed or
/// deleted, crediting a concurrent plan's effective burn limit, while a claimant whose `max_burn_usd_per_hour`
/// is below the warm pod's rate is refused with `OverBurnLimit` and leaves the warm pod untouched.
#[test]
fn a_warm_pods_rate_credits_its_last_holder_and_refuses_a_claimant_below_its_rate() {
    let account = Account::new();
    {
        let mut state = account.mock.state.lock().unwrap();
        state.balance = Some(50.0);
        state.gpu_price = 0.7;
    }
    let warm_creator = SpendGuard::new(
        RunPod::with_base("key".into(), account.mock.base.clone()).unwrap(),
        &account.db,
        SpendPolicy {
            budget_usd: 20.0,
            max_burn_usd_per_hour: 1.2,
            max_pod_age: Duration::from_secs(2 * HOUR as u64),
        },
        SpendLimits::STANDARD,
        now_secs,
    );
    assert_eq!(
        exec_on_a_pod(&account.db, &warm_creator, "exec-warm").pod_id,
        "pod-1"
    );
    account
        .db
        .set_warm("exec-warm", &iso_in_minutes(20))
        .unwrap();
    account
        .db
        .set_exec_owner("exec-warm", &dead_owner())
        .unwrap();

    // A claimant with `max_burn = 0.5` (< 0.7) cannot claim `pod-1`, even inside `pod-1`'s existing limit.
    let too_small = SpendGuard::new(
        RunPod::with_base("key".into(), account.mock.base.clone()).unwrap(),
        &account.db,
        SpendPolicy {
            budget_usd: 20.0,
            max_burn_usd_per_hour: 0.5,
            max_pod_age: Duration::from_secs(HOUR as u64),
        },
        SpendLimits::STANDARD,
        now_secs,
    );
    let refused = claim_pod_1(&account.db, &too_small).unwrap_err();
    assert!(
        matches!(
            refused,
            ClaimRefused::Spend(SpendRefusal::OverBurnLimit { .. })
        ),
        "{refused}"
    );
    let refused_text = refused.to_string();
    assert!(
        refused_text.contains(
            "plan burn limit 0.50 USD per hour would be exceeded: live 0.00 + this pod 0.70"
        ),
        "{refused_text}"
    );
    assert!(
        !refused_text.contains("live longer"),
        "non-extending claim refusal must not claim it extended the pod: {refused_text}"
    );
    assert_eq!(account.db.spend_live_pods().unwrap()[0].holder, "exec-warm");

    // Meanwhile a concurrent exec on another image (`max_burn = 0.9`, `0.3` pod, `current = 1.0`) credits
    // `exec-warm`'s `min(0.7, 1.2) = 0.7` and does not latch a burn halt.
    {
        let mut state = account.mock.state.lock().unwrap();
        state.gpu_price = 0.3;
        state.spend_rate = 0.7;
    }
    let sibling = SpendGuard::new(
        RunPod::with_base("key".into(), account.mock.base.clone()).unwrap(),
        &account.db,
        SpendPolicy {
            budget_usd: 10.0,
            max_burn_usd_per_hour: 0.9,
            max_pod_age: Duration::from_secs(HOUR as u64),
        },
        SpendLimits::STANDARD,
        now_secs,
    );
    let other_digest = "sha256:1111111111111111111111111111111111111111111111111111111111111111";
    let pod = acquire_exec_pod(
        &account.db,
        &sibling,
        &MockRegistry::resolving_to(other_digest),
        &exec_args_with(&EXEC),
        "exec-sibling",
        &WarmProbe {
            reachable: &|_, _| true,
            pause: Duration::ZERO,
        },
        &HashMap::new(),
        Duration::ZERO,
    )
    .unwrap();
    assert_eq!(pod.pod_id, "pod-2");

    account.mock.state.lock().unwrap().spend_rate = 1.0;
    sibling.tick().unwrap();
    assert!(account.db.spend_halt().unwrap().is_none());
}

fn parse_run_args(flags: &[&str]) -> RunArgs {
    let mut argv = vec![
        "poot-orchestrator",
        "run",
        "--gpu-types",
        GPU,
        "--min-cuda-version",
        "12.0",
    ];
    argv.extend_from_slice(flags);
    let Command::Run(args) = Cli::try_parse_from(argv).unwrap().command else {
        panic!("`run` parses to Command::Run");
    };
    args
}

/// POOT-1719 (F2): resuming a sweep onto its own already-held pod (`pod.holder == claim.run_id`) adds `0.0` rate,
/// not a second copy of `pod.price_per_hr`: a `0.70` USD/h pod is admitted under `max_burn = 1.20` (`0.70 <= 1.20
/// < 2 * 0.70`), whereas re-running with `max_burn = 0.60` is refused with `OverBurnLimit { live: 0.70, pod: 0.0 }`.
/// Mutation: replace `if own { 0.0 } else { pod.price_per_hr }` with `pod.price_per_hr` in `admit_claim`.
#[test]
fn resuming_own_pod_does_not_double_count_its_rate_in_admit_claim() {
    let account = Account::new();
    {
        let mut state = account.mock.state.lock().unwrap();
        state.balance = Some(50.0);
        state.gpu_price = 0.7;
    }
    let args = parse_run_args(&["--budget-usd", "20", "--max-price-per-hour", "0.7"]);
    let models = named_models(&["m"]);
    let offset = Rc::new(Cell::new(-HOUR));
    let reads = Rc::clone(&offset);
    let renter = SpendGuard::new(
        RunPod::with_base("key".into(), account.mock.base.clone()).unwrap(),
        &account.db,
        SpendPolicy {
            budget_usd: 20.0,
            max_burn_usd_per_hour: 1.2,
            max_pod_age: Duration::from_secs(3 * HOUR as u64),
        },
        SpendLimits::STANDARD,
        move || now_secs() + reads.get(),
    );
    stored_sweep(&account.db, "run-1", &args, &models, &live_owner(), None);
    let (pod_id, host, port) = provision(
        &renter,
        &args,
        "ssh-ed25519 AAAA",
        "run-1",
        &account.db,
        &SystemClock::start(),
        Duration::ZERO,
    )
    .unwrap();
    assert_eq!(pod_id, "pod-1");
    account
        .db
        .set_pod("run-1", &pod_id, Some(&host), Some(port))
        .unwrap();
    account.db.assign_pod(&pod_id, "run-1").unwrap();
    let gone = dead_owner();
    account.db.set_owner("run-1", &gone).unwrap();
    assert_eq!(account.db.spend_live_pods().unwrap()[0].holder, "run-1");

    // Re-running with `max_burn = 0.60` (< 0.70) refuses with `live = 0.70, pod = 0.0` and leaves `run-1` untouched.
    let too_tight = SpendGuard::new(
        RunPod::with_base("key".into(), account.mock.base.clone()).unwrap(),
        &account.db,
        SpendPolicy {
            budget_usd: 20.0,
            max_burn_usd_per_hour: 0.6,
            max_pod_age: Duration::from_secs(3 * HOUR as u64),
        },
        SpendLimits::STANDARD,
        now_secs,
    );
    let me = ExecOwner::current().unwrap();
    let direct_claim = PodClaim {
        run_id: "run-1",
        recorded: &gone,
        owner: &me,
        pod_id: "pod-1",
        endpoint: Some((&host, port)),
        warm: None,
    };
    let refused = account
        .db
        .claim_pod(&direct_claim, too_tight.claim_admission())
        .unwrap()
        .expect_err("0.70 own pod must be refused under 0.60 max_burn");
    assert!(
        matches!(
            refused,
            ClaimRefused::Spend(SpendRefusal::OverBurnLimit { limit, live, pod })
                if (limit - 0.6).abs() < 1e-9 && (live - 0.7).abs() < 1e-9 && pod.abs() < 1e-9
        ),
        "{refused:?}"
    );
    assert_eq!(account.db.run_owner("run-1").unwrap(), Some(gone));

    // Resuming under `max_burn = 1.20` (`0.70 <= 1.20 < 2 * 0.70 = 1.40`) is admitted through `resolve_run`.
    let resumer = SpendGuard::new(
        RunPod::with_base("key".into(), account.mock.base.clone()).unwrap(),
        &account.db,
        SpendPolicy {
            budget_usd: 20.0,
            max_burn_usd_per_hour: 1.2,
            max_pod_age: Duration::from_secs(3 * HOUR as u64),
        },
        SpendLimits::STANDARD,
        now_secs,
    );
    let (resumed, endpoint) =
        resolve_run(&account.db, &resumer, &args, &models, "abc", Duration::ZERO).unwrap();
    assert_eq!(resumed.id, "run-1");
    assert_eq!(resumed.pod_id.as_deref(), Some("pod-1"));
    assert_eq!(endpoint, Some((host, port)));
}

/// POOT-1719 (F1): `open_sweep_session` seeds `SharedPlan` in memory with dead-owner resumable candidate id(s)
/// before `Ticker::start` and `resolve_open_intents` (without touching `plan_limits` in SQLite yet), so:
/// 1. When a crashed sweep `run-1` left an open `0.70` USD/h create intent and `plan_limits("run-1", 1.20)`,
///    resuming under `max_burn = 1.20` while `spendRate.current = 1.70` latches `HaltKind::Burn` during
///    `resolve_open_intents` instead of double-crediting `1.20 + 0.70 = 1.90` and resuming cleanly.
/// 2. A refused resume (`max_burn = 0.60` on `run-1`'s `0.70` pod) leaves stored `plan_limits("run-1") == 1.20`
///    untouched, and an admitted resume binds `SharedPlan` to `PlanScope::Bound("run-1")`.
#[test]
fn pre_bind_sweep_session_seeds_resumable_candidates_without_double_crediting() {
    // Part 1: crashed `run-1` left an open 0.70 create intent + `plan_limits("run-1", 1.20)` via real `SpendGuard`.
    let dir = unique_temp_dir("f1-open-intent-resume");
    let db_path = dir.join("state.db");
    let state_db = db_path.to_str().unwrap();
    let db = Db::open(state_db).unwrap();
    let mock = Mock::start();
    {
        let mut state = mock.state.lock().unwrap();
        state.balance = Some(100.0);
        state.gpu_price = 0.7;
        state.rented = Some(Vec::new());
        state.next_creates.push_back((
            500,
            r#"{"title":"Internal","status":500,"detail":"gateway timeout"}"#.into(),
        ));
    }
    let args = parse_run_args(&["--budget-usd", "20", "--max-price-per-hour", "0.7"]);
    let models = named_models(&["m"]);
    stored_sweep(&db, "run-1", &args, &models, &dead_owner(), None);

    let crash_time = now_secs() - crate::runpod::RESOLVE_AFTER_SECS - 5;
    let crashed_guard = SpendGuard::new(
        RunPod::with_base("key".into(), mock.base.clone()).unwrap(),
        &db,
        SpendPolicy {
            budget_usd: 20.0,
            max_burn_usd_per_hour: 1.2,
            max_pod_age: Duration::from_secs(3 * HOUR as u64),
        },
        SpendLimits::STANDARD,
        move || crash_time,
    );
    let owner_prefix = db.pod_owner_prefix().unwrap();
    let env = HashMap::new();
    let create_err = crashed_guard
        .create_pod(&CreateSpec {
            owner: &owner_prefix,
            run_id: "run-1",
            class: GPU,
            image: &args.image,
            gpu_type_id: GPU,
            cloud_type: CloudType::Community,
            gpu_count: 1,
            container_disk_gb: 40,
            ports: &["22/tcp"],
            env: &env,
            network_volume_id: None,
            data_center_ids: &[],
        })
        .expect_err("500 response leaves create intent open");
    assert!(
        create_err.downcast_ref::<CreateHold>().is_some(),
        "{create_err:#}"
    );
    assert_eq!(db.open_intents().unwrap().len(), 1);

    // Rogue outside spend pushes `spendRate.current` to `1.70` (> `1.20`, < double-credited `1.90`).
    mock.state.lock().unwrap().spend_rate = 1.7;
    let resume_err =
        match open_sweep_session(&db, state_db, "key", &mock.base, &args, &models, "abc") {
            Ok(session) => {
                panic!(
                    "resume of {} succeeded without latching Burn; halt={:?}",
                    session.run.id,
                    db.spend_halt().unwrap()
                )
            }
            Err(err) => err,
        };
    let halt = db.spend_halt().unwrap().expect(
        "1.70 USD/h > 1.20 effective burn limit must latch Burn during resolve_open_intents",
    );
    assert_eq!(halt.kind, HaltKind::Burn);
    assert!(halt.reason.contains("1.20"), "{}", halt.reason);
    assert!(
        format!("{resume_err:#}").contains("spend halt latched"),
        "{resume_err:#}"
    );

    // Part 2: refused resume leaves stored `plan_limits` untouched, and admitted resume collapses `SharedPlan`.
    let dir2 = unique_temp_dir("f1-refused-leaves-plan-limits");
    let db_path2 = dir2.join("state.db");
    let state_db2 = db_path2.to_str().unwrap();
    let db2 = Db::open(state_db2).unwrap();
    let mock2 = Mock::start();
    {
        let mut state = mock2.state.lock().unwrap();
        state.balance = Some(100.0);
        state.gpu_price = 0.7;
        state.spend_rate = 0.7;
        state.rented = Some(Vec::new());
    }
    // Stale dead-owner candidate `run-0` (whose pod is gone) plus `run-1` (holding `pod-1` at 0.70, `max_burn = 1.20`).
    stored_sweep(
        &db2,
        "run-0",
        &args,
        &models,
        &dead_owner(),
        Some("pod-gone"),
    );
    db2.set_created_at("run-0", "2026-01-01T00:00:00Z").unwrap();
    stored_sweep(&db2, "run-1", &args, &models, &live_owner(), None);
    let initial_time = now_secs() - 60;
    let initial_guard = SpendGuard::new(
        RunPod::with_base("key".into(), mock2.base.clone()).unwrap(),
        &db2,
        SpendPolicy {
            budget_usd: 20.0,
            max_burn_usd_per_hour: 1.2,
            max_pod_age: Duration::from_secs(3 * HOUR as u64),
        },
        SpendLimits::STANDARD,
        move || initial_time,
    );
    let (pod_id, host, port) = provision(
        &initial_guard,
        &args,
        "ssh-ed25519 AAAA",
        "run-1",
        &db2,
        &SystemClock::start(),
        Duration::ZERO,
    )
    .unwrap();
    db2.set_pod("run-1", &pod_id, Some(&host), Some(port))
        .unwrap();
    db2.assign_pod(&pod_id, "run-1").unwrap();
    db2.set_owner("run-1", &dead_owner()).unwrap();
    assert_eq!(
        resumable_candidate_ids(&db2, &args, &models, "abc").unwrap(),
        vec!["run-1".to_string(), "run-0".to_string()]
    );

    let tight_args = parse_run_args(&["--budget-usd", "20", "--max-burn-usd-per-hour", "0.6"]);
    if open_sweep_session(
        &db2,
        state_db2,
        "key",
        &mock2.base,
        &tight_args,
        &models,
        "abc",
    )
    .is_ok()
    {
        panic!("resume with max_burn 0.60 on 0.70 pod must be refused");
    }
    let raw = rusqlite::Connection::open(&db_path2).unwrap();
    let stored_max_burn: f64 = raw
        .query_row(
            "SELECT max_burn FROM plan_limits WHERE plan_id = 'run-1'",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert!(
        (stored_max_burn - 1.2).abs() < 1e-9,
        "refused resume must leave stored plan_limits untouched: {stored_max_burn}"
    );

    let SweepSession {
        rp,
        ticker,
        run: resumed,
        ..
    } = open_sweep_session(&db2, state_db2, "key", &mock2.base, &args, &models, "abc").unwrap();
    assert_eq!(resumed.id, "run-1");
    assert_eq!(
        *rp.shared_plan().lock().unwrap(),
        PlanScope::Bound("run-1".to_string()),
        "admitted resume must bind SharedPlan to PlanScope::Bound(run.id)"
    );
    drop(ticker);
}

/// POOT-1719 (R2-F1a): when two dead-owner resumable candidates `run-0` and `run-1` each hold a `0.70` USD/h
/// pod/open-intent recorded under `max_burn = 1.20`, pre-bind `SpendGuard::tick()` during `resolve_open_intents`
/// checks each candidate against its own recorded cap and replaces at most one candidate's sibling credit
/// (`effective = 1.20 + 0.70 = 1.90`): `spendRate.current = 1.40` does NOT latch `HaltKind::Burn`, whereas
/// `spendRate.current = 2.00 > 1.90` DOES latch `HaltKind::Burn`.
#[test]
fn two_resumable_candidates_do_not_sum_live_rates_or_drop_both_sibling_credits() {
    let setup_two_candidates = |tag: &str| {
        let dir = unique_temp_dir(tag);
        let db_path = dir.join("state.db");
        let state_db = db_path.to_str().unwrap().to_string();
        let db = Db::open(&state_db).unwrap();
        let mock = Mock::start();
        {
            let mut state = mock.state.lock().unwrap();
            state.balance = Some(100.0);
            state.gpu_price = 0.7;
            state.rented = Some(Vec::new());
        }
        let args = parse_run_args(&["--budget-usd", "20", "--max-price-per-hour", "0.7"]);
        let models = named_models(&["m"]);

        // Candidate `run-0` holds live `pod-1` at 0.70 USD/h under `max_burn = 1.20`.
        stored_sweep(&db, "run-0", &args, &models, &live_owner(), None);
        db.set_created_at("run-0", "2026-01-01T00:00:00Z").unwrap();
        let crash_time = now_secs() - crate::runpod::RESOLVE_AFTER_SECS - 5;
        let guard0 = SpendGuard::new(
            RunPod::with_base("key".into(), mock.base.clone()).unwrap(),
            &db,
            SpendPolicy {
                budget_usd: 20.0,
                max_burn_usd_per_hour: 1.2,
                max_pod_age: Duration::from_secs(3 * HOUR as u64),
            },
            SpendLimits::STANDARD,
            move || crash_time,
        );
        let (pod0, host0, port0) = provision(
            &guard0,
            &args,
            "ssh-ed25519 AAAA",
            "run-0",
            &db,
            &SystemClock::start(),
            Duration::ZERO,
        )
        .unwrap();
        assert_eq!(pod0, "pod-1");
        db.set_pod("run-0", &pod0, Some(&host0), Some(port0))
            .unwrap();
        db.assign_pod(&pod0, "run-0").unwrap();
        db.set_owner("run-0", &dead_owner()).unwrap();

        // Candidate `run-1` holds an open 0.70 USD/h create intent under `max_burn = 1.20`.
        stored_sweep(&db, "run-1", &args, &models, &dead_owner(), None);
        mock.state.lock().unwrap().spend_rate = 0.7;
        mock.state.lock().unwrap().next_creates.push_back((
            500,
            r#"{"title":"Internal","status":500,"detail":"gateway timeout"}"#.into(),
        ));
        let guard1 = SpendGuard::new(
            RunPod::with_base("key".into(), mock.base.clone()).unwrap(),
            &db,
            SpendPolicy {
                budget_usd: 20.0,
                max_burn_usd_per_hour: 1.2,
                max_pod_age: Duration::from_secs(3 * HOUR as u64),
            },
            SpendLimits::STANDARD,
            move || crash_time,
        );
        let owner_prefix = db.pod_owner_prefix().unwrap();
        let env = HashMap::new();
        let create_err = guard1
            .create_pod(&CreateSpec {
                owner: &owner_prefix,
                run_id: "run-1",
                class: "run-1-open-class",
                image: &args.image,
                gpu_type_id: GPU,
                cloud_type: CloudType::Community,
                gpu_count: 1,
                container_disk_gb: 40,
                ports: &["22/tcp"],
                env: &env,
                network_volume_id: None,
                data_center_ids: &[],
            })
            .expect_err("500 response leaves run-1's create intent open");
        assert!(
            create_err.downcast_ref::<CreateHold>().is_some(),
            "{create_err:#}"
        );
        drop(guard1);
        drop(guard0);
        assert_eq!(
            resumable_candidate_ids(&db, &args, &models, "abc").unwrap(),
            vec!["run-1".to_string(), "run-0".to_string()]
        );
        (db, state_db, mock, args, models)
    };

    // 1. `spendRate.current = 1.40` (0.70 + 0.70 <= 1.20 + 0.70 = 1.90) does NOT latch `HaltKind::Burn`.
    let (db, state_db, mock, args, models) = setup_two_candidates("r2f1-two-candidates-ok");
    mock.state.lock().unwrap().spend_rate = 1.4;
    let SweepSession {
        rp,
        ticker,
        run: resumed,
        ..
    } = open_sweep_session(&db, &state_db, "key", &mock.base, &args, &models, "abc")
        .expect("two 0.70 candidates under max_burn 1.20 at current 1.40 must not latch Burn");
    assert_eq!(resumed.id, "run-1");
    assert_eq!(
        *rp.shared_plan().lock().unwrap(),
        PlanScope::Bound("run-1".to_string())
    );
    assert!(
        db.spend_halt().unwrap().is_none(),
        "1.40 <= 1.90 must not latch Burn: {:?}",
        db.spend_halt().unwrap()
    );
    assert_eq!(
        db.pod_id_for_run("run-0").unwrap().as_deref(),
        Some("pod-1"),
        "sibling candidate run-0 must remain untouched on pod-1"
    );
    drop(ticker);

    // 2. `spendRate.current = 2.00 > 1.90` (< double-credited 2.60) DOES latch `HaltKind::Burn`.
    let (db2, state_db2, mock2, args2, models2) = setup_two_candidates("r2f1-two-candidates-burn");
    mock2.state.lock().unwrap().spend_rate = 2.0;
    let err = match open_sweep_session(
        &db2,
        &state_db2,
        "key",
        &mock2.base,
        &args2,
        &models2,
        "abc",
    ) {
        Ok(session) => panic!(
            "current 2.00 > effective 1.90 must latch Burn, not resume {}; halt={:?}",
            session.run.id,
            db2.spend_halt().unwrap()
        ),
        Err(err) => err,
    };
    let halt = db2
        .spend_halt()
        .unwrap()
        .expect("2.00 > 1.90 effective burn limit must latch Burn during resolve_open_intents");
    assert_eq!(halt.kind, HaltKind::Burn);
    assert!(halt.reason.contains("1.90"), "{}", halt.reason);
    assert!(format!("{err:#}").contains("spend halt latched"), "{err:#}");
}

/// POOT-1719 (R2-F1b): when `run-1` holds a `0.70` USD/h pod recorded under `plan_limits = 1.20` (`spendRate.current
/// = 0.70`) and an open `create_intents` row forces `resolve_open_intents` to tick before `resolve_run`, invoking
/// `open_sweep_session` with `max_burn = 0.60` (both plain resume and `--reuse-pod <other>`) refuses cleanly in
/// `admit_claim` (`OverBurnLimit`) without latching `HaltKind::Burn`; and `--reuse-pod <other>` excludes `run-1`
/// from `resumable_candidate_ids`.
#[test]
fn open_intent_tight_burn_or_reuse_pod_refuses_cleanly_without_latching_burn() {
    let setup_single_candidate = |tag: &str| {
        let dir = unique_temp_dir(tag);
        let db_path = dir.join("state.db");
        let state_db = db_path.to_str().unwrap().to_string();
        let db = Db::open(&state_db).unwrap();
        let mock = Mock::start();
        {
            let mut state = mock.state.lock().unwrap();
            state.balance = Some(100.0);
            state.gpu_price = 0.7;
            state.rented = Some(Vec::new());
        }
        let args = parse_run_args(&["--budget-usd", "20", "--max-price-per-hour", "0.7"]);
        let models = named_models(&["m"]);

        // `run-1` holds `pod-1` at 0.70 USD/h under `plan_limits("run-1") = 1.20`.
        stored_sweep(&db, "run-1", &args, &models, &live_owner(), None);
        let initial_time = now_secs() - crate::runpod::RESOLVE_AFTER_SECS - 60;
        let guard1 = SpendGuard::new(
            RunPod::with_base("key".into(), mock.base.clone()).unwrap(),
            &db,
            SpendPolicy {
                budget_usd: 20.0,
                max_burn_usd_per_hour: 1.2,
                max_pod_age: Duration::from_secs(3 * HOUR as u64),
            },
            SpendLimits::STANDARD,
            move || initial_time,
        );
        let (pod1, host1, port1) = provision(
            &guard1,
            &args,
            "ssh-ed25519 AAAA",
            "run-1",
            &db,
            &SystemClock::start(),
            Duration::ZERO,
        )
        .unwrap();
        assert_eq!(pod1, "pod-1");
        db.set_pod("run-1", &pod1, Some(&host1), Some(port1))
            .unwrap();
        db.assign_pod(&pod1, "run-1").unwrap();
        db.set_owner("run-1", &dead_owner()).unwrap();
        drop(guard1);

        // Insert a due, once-missed absent open intent (`rate = 0.05`, `max_burn = 0.55`) so
        // `resolve_open_intents` calls `rp.tick()` before `resolve_run` and closes the intent on the first list.
        let sent_at = now_secs() - crate::runpod::RESOLVE_AFTER_SECS - 10;
        db.upsert_plan_limit("exec-absent", 0.55, sent_at).unwrap();
        let intent_id = db
            .insert_intent(
                &NewIntent {
                    plan_id: "exec-absent",
                    class: "absent-class",
                    gpu: GPU,
                    cloud: "COMMUNITY",
                    rate: 0.05,
                    expires_at: sent_at + HOUR,
                },
                sent_at,
            )
            .unwrap();
        assert!(
            !db.intent_missed(
                intent_id,
                now_secs() - crate::runpod::MISS_SPACING_SECS - 5,
                crate::runpod::MISS_SPACING_SECS,
            )
            .unwrap()
        );
        (db, state_db, mock, args, models, initial_time)
    };

    // 1. Plain open-intent resume with `max_burn = 0.60` against `run-1`'s `0.70` pod (`spendRate.current = 0.70`):
    //    `admit_claim` refuses cleanly with `OverBurnLimit` without latching `HaltKind::Burn`.
    let (db, state_db, mock, _args, models, _) = setup_single_candidate("r2f1-tight-plain");
    mock.state.lock().unwrap().spend_rate = 0.7;
    let tight_args = parse_run_args(&["--budget-usd", "20", "--max-burn-usd-per-hour", "0.6"]);
    let err = match open_sweep_session(
        &db,
        &state_db,
        "key",
        &mock.base,
        &tight_args,
        &models,
        "abc",
    ) {
        Ok(session) => panic!("tight 0.60 resume must not admit {}", session.run.id),
        Err(err) => err,
    };
    assert!(
        db.spend_halt().unwrap().is_none(),
        "tight 0.60 resume must not latch HaltKind::Burn: {:?}",
        db.spend_halt().unwrap()
    );
    let text = format!("{err:#}");
    assert!(
        text.contains(
            "plan burn limit 0.60 USD per hour would be exceeded: live 0.70 + this pod 0.00"
        ),
        "expected OverBurnLimit from admit_claim, got: {text}"
    );

    // 2. `--reuse-pod pod-2` with `max_burn = 0.60` (and another `0.70` idle pod `pod-2`) excludes `run-1` from
    //    `resumable_candidate_ids` and refuses cleanly with `OverBurnLimit` without latching `HaltKind::Burn`.
    let (db2, state_db2, mock2, args2, models2, initial_time2) =
        setup_single_candidate("r2f1-tight-reuse");
    let guard2 = SpendGuard::new(
        RunPod::with_base("key".into(), mock2.base.clone()).unwrap(),
        &db2,
        SpendPolicy {
            budget_usd: 20.0,
            max_burn_usd_per_hour: 1.2,
            max_pod_age: Duration::from_secs(3 * HOUR as u64),
        },
        SpendLimits::STANDARD,
        move || initial_time2,
    );
    stored_sweep(&db2, "run-idle", &args2, &models2, &live_owner(), None);
    let (pod2, host2, port2) = provision(
        &guard2,
        &args2,
        "ssh-ed25519 AAAA",
        "run-idle",
        &db2,
        &SystemClock::start(),
        Duration::ZERO,
    )
    .unwrap();
    assert_eq!(pod2, "pod-2");
    db2.set_pod("run-idle", &pod2, Some(&host2), Some(port2))
        .unwrap();
    db2.release_pod(&pod2).unwrap();
    db2.set_status("run-idle", "done").unwrap();

    let reuse_tight = parse_run_args(&[
        "--budget-usd",
        "20",
        "--max-burn-usd-per-hour",
        "0.6",
        "--reuse-pod",
        "pod-2",
    ]);
    assert!(
        resumable_candidate_ids(&db2, &reuse_tight, &models2, "abc")
            .unwrap()
            .is_empty(),
        "--reuse-pod pod-2 must exclude candidate run-1 holding pod-1"
    );

    mock2.state.lock().unwrap().spend_rate = 0.7;
    let err2 = match open_sweep_session(
        &db2,
        &state_db2,
        "key",
        &mock2.base,
        &reuse_tight,
        &models2,
        "abc",
    ) {
        Ok(session) => panic!(
            "--reuse-pod pod-2 under 0.60 must refuse {}",
            session.run.id
        ),
        Err(err) => err,
    };
    assert!(
        db2.spend_halt().unwrap().is_none(),
        "--reuse-pod pod-2 under 0.60 must not latch HaltKind::Burn: {:?}",
        db2.spend_halt().unwrap()
    );
    let text2 = format!("{err2:#}");
    assert!(
        text2.contains(
            "plan burn limit 0.60 USD per hour would be exceeded: live 0.00 + this pod 0.70"
        ),
        "expected OverBurnLimit from admit_claim on pod-2, got: {text2}"
    );

    // 3. `--reuse-pod pod-2` (`0.50` pod, `max_burn = 0.90`, `spendRate.current = 1.50`) keeps `run-1`'s `0.70`
    //    sibling credit because `resumable_candidate_ids` excluded `run-1` (`0.90 + 0.50 = 1.40 < 1.50 <= 2.10`).
    let (db3, state_db3, mock3, args3, models3, initial_time3) =
        setup_single_candidate("r2f1-reuse-sibling-credit");
    mock3.state.lock().unwrap().gpu_price = 0.5;
    let guard3 = SpendGuard::new(
        RunPod::with_base("key".into(), mock3.base.clone()).unwrap(),
        &db3,
        SpendPolicy {
            budget_usd: 20.0,
            max_burn_usd_per_hour: 1.0,
            max_pod_age: Duration::from_secs(3 * HOUR as u64),
        },
        SpendLimits::STANDARD,
        move || initial_time3,
    );
    stored_sweep(&db3, "run-idle-half", &args3, &models3, &live_owner(), None);
    let (pod3, host3, port3) = provision(
        &guard3,
        &args3,
        "ssh-ed25519 AAAA",
        "run-idle-half",
        &db3,
        &SystemClock::start(),
        Duration::ZERO,
    )
    .unwrap();
    assert_eq!(pod3, "pod-2");
    db3.set_pod("run-idle-half", &pod3, Some(&host3), Some(port3))
        .unwrap();
    db3.release_pod(&pod3).unwrap();
    db3.set_status("run-idle-half", "done").unwrap();

    mock3.state.lock().unwrap().spend_rate = 1.5;
    let reuse_ok = parse_run_args(&[
        "--budget-usd",
        "20",
        "--max-burn-usd-per-hour",
        "0.9",
        "--reuse-pod",
        "pod-2",
    ]);
    let SweepSession {
        rp: reuse_rp,
        ticker: reuse_ticker,
        run: reused_run,
        ..
    } = open_sweep_session(
        &db3,
        &state_db3,
        "key",
        &mock3.base,
        &reuse_ok,
        &models3,
        "abc",
    )
    .expect("--reuse-pod pod-2 must keep run-1's 0.70 sibling credit and succeed at 1.50");
    assert_eq!(reused_run.pod_id.as_deref(), Some("pod-2"));
    assert_eq!(
        *reuse_rp.shared_plan().lock().unwrap(),
        PlanScope::Bound(reused_run.id)
    );
    assert!(db3.spend_halt().unwrap().is_none());
    drop(reuse_ticker);
}
