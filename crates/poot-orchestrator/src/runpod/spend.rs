//! The `SpendGuard`: the one way to create a pod, or to give one more time to live.
//!
//! The raw `POST /v2/pods` is private to the `runpod` module tree, so every create goes through [`SpendGuard`].
//! Before a create the guard refuses when
//!
//! - a halt is latched (the durable latch in the state database, set by `poot-orchestrator halt`, by a refusal
//!   that every create would get (401, 402, 413, 422), by a pod without a price, by a breaker or by a burn above
//!   the plan's maximum), or
//! - an earlier create of the plan's GPU class has no known outcome, or
//! - the catalog does not price the GPU (a pod without a price cannot be budgeted), or
//! - a breaker (creates per plan, creates per hour) is spent, or
//! - the per-plan budget cannot cover the pod's worst case (its price over the plan's maximum pod age), or
//! - the balance cannot be read, or `balance - committed` is below the reserve that pays for gathering and deleting
//!   every live pod plus a margin, or
//! - `GET /v2/account/limits` cannot be read, or the plan's own live rate plus the new pod exceeds the plan's
//!   `max_burn_usd_per_hour`, or `spendRate.current` already exceeds the plan's effective burn limit (which latches
//!   a `burn` halt), or `spendRate.current + price` exceeds Runpod's `spendRate.limit` ceiling.
//!
//! It then records the plan's burn limit in `plan_limits`, commits a create intent carrying that liability, and
//! only then sends the POST, with the intent's id in the pod's name. An answer that does not prove the outcome
//! ([`CreateHold::Ambiguous`]) leaves the intent open and its liability committed until a pod list resolves it
//! (`intents` module).
//!
//! After a create it refuses a pod whose answer carries no price (it deletes it and latches a halt).
//!
//! A pod's limit is its own: the create records it explicitly (`ledger.expires_at`) from its plan's maximum pod
//! age, and every process judges the pod, and counts what it may still bill, by that record, never by its own
//! plan. Each pod also records who holds it and over which span (`pod_holders`): a plan holds its pod from the
//! create, and a pool lease grant or mid-lease deadline extension ([`SpendGuard::admit_pool_deadline`]) moves the
//! pod to the leasing job's plan and raises its deadline like spending: no halt latched, the leasing plan's
//! budget covers what the lease gives it, and the balance keeps the reserve. A lease also requires the leasing
//! plan's live rate with the pod to stay within its `max_burn_usd_per_hour` and records that cap in
//! `plan_limits`. An extension never moves the limit earlier, and neither a pod past it nor one the ledger does
//! not hold is extended. Both per-plan budgets and [`SpendGuard::settle`] count pod spend by holder span.
//!
//! Per-tick account duties moved to the pool scheduler with ADR-0121 stage 3: [`check_account_burn_violation`]
//! (called by the scheduler's Observe step with the `spendRate` it just read) latches `burn`, `resolve_intents`
//! runs on the same list the scheduler already fetched, and `decide` runs the hard stop of a latched halt
//! ([`PodStop`]): creates stopped, a bounded time to gather (none for `halt --now`), then every live pod deleted.
//! [`settle_step`] compares the balance delta with the ledger once a plan drains: the client's [`SpendGuard::settle`]
//! waits up to a bounded posting window when a lagging billing step leaves the delta short of the ledger, and the
//! scheduler polls the same comparison on later ticks for a plan whose client is gone. The baseline is the balance
//! recorded with the plan's first create (`budgets`), and a plan's settlement is concluded once.
//!
//! Design: POOT-ADR-0121, design sections 5.5 to 5.7.

use std::cell::RefCell;
use std::collections::HashSet;
use std::time::Duration;

use super::intents::CreateHold;
use super::{
    BillingBalance, BillingMode, CatalogPrice, CloudType, CreateError, CreateSpec, GpuCatalog, Pod,
    RunPod, RunpodError, SpendRate, is_rate_limited, is_unauthorized, normalize_gpu_type_id,
};
use crate::clock::Clock;
use crate::db::{
    ClearHaltOutcome, Db, DbError, Halt, HaltKind, LedgerPod, NewIntent, OpenIntent, PlanBurn,
};
use crate::logging::{format_error_chain, log};
use crate::workflow::PodCreate;

/// Typed errors for guarded pod creation, spend checks, and reserve verification.
#[derive(Debug, thiserror::Error)]
pub(crate) enum SpendError {
    #[error(transparent)]
    Refusal(#[from] SpendRefusal),
    #[error(transparent)]
    Hold(#[from] CreateHold),
    #[error(transparent)]
    CandidateDenied(#[from] CandidateDenied),
    #[error(transparent)]
    Runpod(#[from] RunpodError),
    #[error(transparent)]
    Db(#[from] DbError),
    #[error("{operation}")]
    Context {
        operation: &'static str,
        #[source]
        source: RunpodError,
    },
    #[error("plan {plan_id} has no recorded row in `budgets`")]
    MissingPlanBudget { plan_id: String },
    #[error("pod {pod_id} reported no price and could not be deleted; it may be billing")]
    DeletePricelessPod {
        pod_id: String,
        #[source]
        source: Box<SpendError>,
    },
}

impl SpendError {
    pub(crate) fn status(&self) -> Option<u16> {
        match self {
            Self::Runpod(err) => err.status(),
            Self::Context { source, .. } => source.status(),
            _ => None,
        }
    }

    pub(crate) fn create_error(&self) -> Option<&CreateError> {
        match self {
            Self::Runpod(err) => err.create_error(),
            _ => None,
        }
    }
}

impl From<CreateError> for SpendError {
    fn from(error: CreateError) -> Self {
        Self::Runpod(RunpodError::Create(error))
    }
}

type Result<T, E = SpendError> = std::result::Result<T, E>;

/// Floating-point slack for hourly USD rate sums so binary representation rounding (e.g. `0.2 + 0.7 < 0.9` in
/// IEEE-754 `f64`) does not false-trip an exact boundary.
const RATE_EPSILON: f64 = 1e-9;

/// Hard ceiling on how long any pod may live from `created_at` (`12 h`, ADR-0121 owner Q3).
pub(crate) const MAX_POD_AGE: Duration = Duration::from_secs(12 * 3600);

/// How long a `(gpu, cloud)` candidate is skipped after Runpod answers 403 (`CandidateDenied`, design 6.1).
pub(crate) const CANDIDATE_DENIED_SECS: i64 = 24 * 3600;

/// Candidate `(gpu, cloud)` is inside its 24 h skip window after an earlier HTTP 403 refusal.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{gpu} in {cloud} was denied (403) and is skipped until {until}: {reason}")]
pub(crate) struct CandidateDenied {
    pub(crate) gpu: String,
    pub(crate) cloud: CloudType,
    pub(crate) until: i64,
    pub(crate) reason: String,
}

/// What one plan may spend.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SpendPolicy {
    /// The most this plan may spend in total (USD), across the pods it creates and the holder spans of pods it
    /// takes over. Mandatory, no default, never renews.
    pub(crate) budget_usd: f64,
    /// The most this plan itself may burn per hour (USD per hour), including outside untracked spend. Concurrent
    /// plans recorded in `plan_limits` add `min(db_live_rate(P), max_burn(P))` to the account-wide ceiling this
    /// plan's tick and create checks compare `spendRate.current` against.
    pub(crate) max_burn_usd_per_hour: f64,
    /// The longest this plan may hold a pod, from the create that rents it or the claim that takes it over. It is
    /// recorded with the pod ([`LedgerPod::expires_at`]); no process judges another plan's pod by it.
    pub(crate) max_pod_age: Duration,
}

/// The fixed knobs of the guard. [`SpendLimits::STANDARD`] is what production runs with.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SpendLimits {
    /// USD kept beyond the cost of gathering and deleting every live pod.
    pub(crate) reserve_margin_usd: f64,
    /// How long gathering and deleting a pod may take; the reserve pays for it, and a halt that stops running pods
    /// after a gather waits this long before it deletes.
    pub(crate) gather_window: Duration,
    /// Most creates one plan may make.
    pub(crate) max_creates_per_plan: u32,
    /// Most creates all plans together may make in one hour.
    pub(crate) max_creates_per_hour: u32,
    /// A balance delta may differ from the ledger by this fraction of the ledger (or `settle_floor_usd`).
    pub(crate) settle_tolerance: f64,
    pub(crate) settle_floor_usd: f64,
    /// How long [`SpendGuard::settle`] waits for a lagging balance to catch up to the ledger before latching a
    /// mismatch, and how often it looks. Runpod posts pod charges in steps about every five minutes.
    pub(crate) settle_window: Duration,
    pub(crate) settle_poll: Duration,
    /// Hard ceiling on how long any pod may live (`created_at + max_pod_age`, default 12 h).
    pub(crate) max_pod_age: Duration,
}

impl SpendLimits {
    /// Per-plan create ceiling for a plan of `jobs` job(s) (`2 * jobs + 2`, ADR-0121 owner Q3).
    pub(crate) const fn max_creates_for_jobs(jobs: u32) -> u32 {
        jobs.saturating_mul(2).saturating_add(2)
    }

    /// [`SpendLimits::STANDARD`] sized for a plan of `jobs` job(s) (at least 1).
    pub(crate) const fn for_jobs(jobs: u32) -> SpendLimits {
        let jobs = if jobs == 0 { 1 } else { jobs };
        SpendLimits {
            max_creates_per_plan: Self::max_creates_for_jobs(jobs),
            ..Self::STANDARD
        }
    }

    pub(crate) const STANDARD: SpendLimits = SpendLimits {
        reserve_margin_usd: 1.0,
        gather_window: Duration::from_secs(10 * 60),
        max_creates_per_plan: Self::max_creates_for_jobs(1),
        max_creates_per_hour: 4,
        settle_tolerance: 0.10,
        settle_floor_usd: 0.10,
        settle_window: Duration::from_secs(8 * 60),
        settle_poll: Duration::from_secs(15),
        max_pod_age: MAX_POD_AGE,
    };
}

/// Format every active halt as `kind: reason` separated by `"; "` so no halt hides another.
pub(crate) fn format_halts(halts: &[Halt]) -> String {
    halts
        .iter()
        .map(|halt| format!("{}: {}", halt.kind, halt.reason))
        .collect::<Vec<_>>()
        .join("; ")
}

/// Why the guard refused to spend. Never a capacity miss: waiting does not fix it.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub(crate) enum SpendRefusal {
    #[error(
        "spend halt latched ({}); nothing more is spent until a human runs `poot-orchestrator halt --clear <id> --reason <text>`",
        format_halts(.0)
    )]
    Halted(Vec<Halt>),
    #[error(
        "the state database changed schema under this process (`state reset`), so it spends nothing"
    )]
    SchemaChanged,
    #[error("{gpu} in {cloud} has no catalog price, so the pod cannot be budgeted")]
    NoCatalogPrice { gpu: String, cloud: String },
    #[error("the created pod {pod_id} reported no price, so it cannot be budgeted: it was deleted")]
    NoPodPrice { pod_id: String },
    #[error("the balance could not be read, so nothing is spent: {0}")]
    BalanceUnreadable(String),
    #[error(
        "balance {balance:.2} USD minus committed {committed:.2} USD leaves less than the reserve {reserve:.2} USD"
    )]
    BelowReserve {
        balance: f64,
        committed: f64,
        reserve: f64,
    },
    #[error(
        "plan budget {budget:.2} USD would be exceeded: spent {spent:.2} + committed {committed:.2} + this pod {pod:.2}"
    )]
    OverBudget {
        budget: f64,
        spent: f64,
        committed: f64,
        pod: f64,
    },
    #[error(
        "plan burn limit {limit:.2} USD per hour would be exceeded: live {live:.2} + this pod {pod:.2}"
    )]
    OverBurnLimit { limit: f64, live: f64, pod: f64 },
    #[error(
        "account spend limit {limit:.2} USD per hour would be exceeded: current {current:.2} + this pod {pod:.2}"
    )]
    OverAccountSpendLimit { limit: f64, current: f64, pod: f64 },
    #[error("pod {pod_id} reached its maximum age and can no longer be leased")]
    PodAgeExceeded { pod_id: String },
    #[error("create breaker: {0}")]
    Breaker(String),
}

/// Evaluate POOT-1719 / ADR-0121 account-wide and per-plan burn rules across all active plans in `burns`:
/// 1. Every active plan `P` must satisfy `P.live_rate <= P.max_burn` (unrecorded holders have `max_burn = 0.0`,
///    so this fails closed instead of ignoring them).
/// 2. `account_spend_rate` must not exceed the strictest active plan's effective ceiling:
///    `min_{P} (P.max_burn + sum_{Q != P} min(Q.live_rate, Q.max_burn))`.
///
/// Returns `Some(reason)` when a `HaltKind::Burn` must be latched.
pub(crate) fn check_account_burn_violation(
    burns: &[PlanBurn],
    account_spend_rate: f64,
) -> Option<String> {
    if burns.is_empty() {
        return None;
    }
    for b in burns {
        if b.live_rate > b.max_burn + RATE_EPSILON {
            return Some(format!(
                "plan {} live rate {:.2} USD/h exceeds its max_burn {:.2} USD/h",
                b.plan_id, b.live_rate, b.max_burn
            ));
        }
    }
    let total_credit = sibling_burn_credit(burns, None);
    let mut strictest: Option<(f64, &str, f64, f64)> = None;
    for b in burns {
        let own_credit = plan_burn_credit(b);
        let others = (total_credit - own_credit).max(0.0);
        let effective = b.max_burn + others;
        if strictest.is_none_or(|(best, _, _, _)| effective < best) {
            strictest = Some((effective, b.plan_id.as_str(), b.max_burn, others));
        }
    }
    if let Some((effective, plan_id, plan_cap, others)) = strictest
        && account_spend_rate > effective + RATE_EPSILON
    {
        return Some(format!(
            "account spend rate {account_spend_rate:.2} USD/h exceeds effective burn limit {effective:.2} USD/h \
             (plan {plan_id} cap {plan_cap:.2} + sibling credit {others:.2})"
        ));
    }
    None
}

pub(crate) struct SpendGuard<'a> {
    rp: RunPod,
    db: &'a Db,
    policy: SpendPolicy,
    limits: SpendLimits,
    now: Box<dyn Fn() -> i64 + 'a>,
    /// Plans for which this guard invocation has already inserted a row in `budgets`.
    recorded_budgets: RefCell<HashSet<String>>,
}

/// Check the prepaid balance reserve against `live` ledger pods, `open` intents, and `added` new liability at
/// `added_rate` USD/h. A `POSTPAID` account skips the balance floor while keeping budgets, breakers, and burn
/// limits (design 5.5).
fn check_reserve_with_limits(
    live: &[LedgerPod],
    open: &[OpenIntent],
    balance: BillingBalance,
    added: f64,
    added_rate: f64,
    now: i64,
    limits: &SpendLimits,
) -> Result<(), SpendRefusal> {
    if balance.mode == BillingMode::Postpaid {
        return Ok(());
    }
    let committed: f64 = live
        .iter()
        .map(|pod| pod.remaining_commitment(now))
        .chain(open.iter().map(OpenIntent::liability))
        .fold(0.0, |total, cost| total + cost)
        + added;
    let rates: f64 = live
        .iter()
        .map(|pod| pod.price_per_hr)
        .chain(open.iter().map(|intent| intent.rate))
        .fold(0.0, |total, rate| total + rate)
        + added_rate;
    let reserve = limits.reserve_margin_usd + rates * (limits.gather_window.as_secs_f64() / 3600.0);
    if balance.amount - committed < reserve {
        return Err(SpendRefusal::BelowReserve {
            balance: balance.amount,
            committed,
            reserve,
        });
    }
    Ok(())
}

/// Verify that the live account balance restores the reserve before clearing `payment` halt `id`, then clear
/// only `id` inside the same `IMMEDIATE` transaction so no create can interleave between the reserve check and
/// the clear.
pub(crate) fn verify_reserve_for_payment_clear(
    db: &Db,
    rp: &RunPod,
    id: i64,
    reason: &str,
    now: i64,
) -> Result<ClearHaltOutcome> {
    let balance = match rp.balance() {
        Ok(balance) => balance,
        Err(e) => {
            if is_unauthorized(&e) {
                let why = format!("Runpod answered 401 on balance: {}", format_error_chain(&e));
                log(format!("SPEND HALT ({}): {why}", HaltKind::Key));
                db.latch_halt(HaltKind::Key, &why, now)?;
                return Err(SpendRefusal::Halted(db.spend_halts()?).into());
            }
            return Err(SpendRefusal::BalanceUnreadable(format_error_chain(&e)).into());
        }
    };
    db.spend_atomically_with(|| {
        let live = db.spend_live_pods()?;
        let open = db.open_intents()?;
        check_reserve_with_limits(&live, &open, balance, 0.0, 0.0, now, &SpendLimits::STANDARD)?;
        Ok(db.clear_halt_by_id(id, reason, now)?)
    })
}

/// The halt a definite refusal latches: the ones no other candidate could escape.
fn refusal_halt(status: u16) -> Option<HaltKind> {
    match status {
        401 => Some(HaltKind::Key),
        402 => Some(HaltKind::Payment),
        413 | 422 => Some(HaltKind::Contract),
        _ => None,
    }
}

/// Live hourly rate attributed to `plan_id` in `burns` (`0.0` when `plan_id` holds nothing).
fn live_rate_of(burns: &[PlanBurn], plan_id: &str) -> f64 {
    burns
        .iter()
        .filter(|b| b.plan_id == plan_id)
        .map(|b| b.live_rate)
        .fold(0.0, |total, rate| total + rate)
}

/// Burn credit one plan row contributes (`0.0` when `plan_limits` has no entry for it).
fn plan_burn_credit(burn: &PlanBurn) -> f64 {
    burn.live_rate.min(burn.max_burn).max(0.0)
}

/// Credit granted to concurrent plans `P` outside `self_plan`: `sum_{P != self} min(db_live_rate(P), max_burn(P))`.
/// Passing `None` sums credit across every row in `burns`.
fn sibling_burn_credit(burns: &[PlanBurn], self_plan: Option<&str>) -> f64 {
    burns
        .iter()
        .filter(|b| self_plan != Some(b.plan_id.as_str()))
        .map(plan_burn_credit)
        .fold(0.0, |total, credit| total + credit)
}

/// The balance/ledger comparison design 5.5's drain reconciliation makes, once. The client's `run` waits for a
/// lagging charge inside [`SpendGuard::settle`]; the scheduler polls [`settle_step`] on later ticks instead of
/// blocking its own tick. Both read the comparison from here, so it is computed in one place.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Reconciliation {
    /// A `POSTPAID` account has no prepaid balance to diff: the ledger figure is the reconciliation.
    Postpaid { ledger: f64 },
    /// The balance and the ledger agree within the tolerance.
    Agreed { delta: f64, ledger: f64 },
    /// The balance has fallen short of the ledger by more than the tolerance: a charge may still be posting.
    Short {
        delta: f64,
        ledger: f64,
        tolerance: f64,
    },
    /// The balance has fallen further than the ledger by more than the tolerance: an overspend.
    Over {
        delta: f64,
        ledger: f64,
        tolerance: f64,
    },
}

impl Reconciliation {
    /// Why a mismatch latches `mismatch`, for the two arms that are one.
    pub(crate) fn mismatch_reason(&self) -> Option<String> {
        match self {
            Self::Postpaid { .. } | Self::Agreed { .. } => None,
            Self::Short {
                delta,
                ledger,
                tolerance,
            }
            | Self::Over {
                delta,
                ledger,
                tolerance,
            } => Some(format!(
                "the balance fell by {delta:.2} USD but the ledger accounts for {ledger:.2} \
                 (tolerance {tolerance:.2})"
            )),
        }
    }

    /// The two figures `(balance delta, ledger)` this reading compared (`POSTPAID` has no balance delta).
    pub(crate) fn figures(&self) -> (f64, f64) {
        match self {
            Self::Postpaid { ledger } => (0.0, *ledger),
            Self::Agreed { delta, ledger }
            | Self::Short { delta, ledger, .. }
            | Self::Over { delta, ledger, .. } => (*delta, *ledger),
        }
    }
}

/// Why [`settle_step`] could not produce a reading. The message names what failed; `source()` carries the
/// cause, so the chain prints it once.
#[derive(Debug, thiserror::Error)]
pub(crate) enum SettleError {
    /// The balance read (or the 401 latch's write) failed. The caller's own window decides whether to retry.
    #[error("the balance read after the drain failed")]
    Balance(#[source] RunpodError),
    /// A state-database error before or after the balance read: retrying cannot help.
    #[error("the state database failed while settling the drain")]
    Other(#[source] DbError),
}

/// One reading of the plan's drain reconciliation (design 5.5): the balance fall since the plan's baseline in
/// `budgets`, against the guard's ledger over the same window. `None` when the plan recorded no baseline (it
/// never created a pod). A 401 on the balance latches `key`; every other read error is returned for the caller's
/// retry policy. This is the only place the delta, the ledger figure and the tolerance are computed.
pub(crate) fn settle_step(
    db: &Db,
    rp: &RunPod,
    plan_id: &str,
    now: impl Fn() -> i64,
    limits: &SpendLimits,
) -> Result<Option<Reconciliation>, SettleError> {
    let Some((first, since)) = db.plan_baseline(plan_id).map_err(SettleError::Other)? else {
        return Ok(None);
    };
    if first.mode == BillingMode::Postpaid {
        return Ok(Some(Reconciliation::Postpaid {
            ledger: db
                .ledger_spend_since(since, now())
                .map_err(SettleError::Other)?,
        }));
    }
    let last = match rp.balance() {
        Ok(last) => last,
        Err(e) => {
            if is_unauthorized(&e) {
                let reason = format!("Runpod answered 401 on balance: {}", format_error_chain(&e));
                log(format!("SPEND HALT ({}): {reason}", HaltKind::Key));
                db.latch_halt(HaltKind::Key, &reason, now())
                    .map_err(SettleError::Other)?;
            }
            return Err(SettleError::Balance(e));
        }
    };
    let now = now();
    if last.mode == BillingMode::Postpaid {
        return Ok(Some(Reconciliation::Postpaid {
            ledger: db
                .ledger_spend_since(since, now)
                .map_err(SettleError::Other)?,
        }));
    }
    let delta = first.amount - last.amount;
    let ledger = db
        .ledger_spend_since(since, now)
        .map_err(SettleError::Other)?;
    let tolerance = (ledger * limits.settle_tolerance).max(limits.settle_floor_usd);
    Ok(Some(if (delta - ledger).abs() <= tolerance {
        Reconciliation::Agreed { delta, ledger }
    } else if ledger - delta > tolerance {
        Reconciliation::Short {
            delta,
            ledger,
            tolerance,
        }
    } else {
        Reconciliation::Over {
            delta,
            ledger,
            tolerance,
        }
    }))
}

impl<'a> SpendGuard<'a> {
    pub(crate) fn new(
        rp: RunPod,
        db: &'a Db,
        policy: SpendPolicy,
        limits: SpendLimits,
        now: impl Fn() -> i64 + 'a,
    ) -> SpendGuard<'a> {
        SpendGuard {
            rp,
            db,
            policy,
            limits,
            now: Box::new(now),
            recorded_budgets: RefCell::new(HashSet::new()),
        }
    }

    fn effective_max_pod_age(&self) -> Duration {
        self.policy.max_pod_age.min(self.limits.max_pod_age)
    }

    /// Record `plan_id`'s budget and burn ceiling once per plan. `baseline` is the balance read just before the
    /// plan's first create (or lease admission) and the instant it was read: [`SpendGuard::settle`] diffs the
    /// balance against the ledger from it (design 5.5). It is written only with the first row.
    fn ensure_budget_recorded(
        &self,
        plan_id: &str,
        now: i64,
        baseline: Option<(&BillingBalance, i64)>,
    ) -> Result<bool> {
        if self.recorded_budgets.borrow().contains(plan_id) {
            return Ok(false);
        }
        if let Some(existing) = self.db.latest_budget(plan_id)?
            && (existing.budget_usd - self.policy.budget_usd).abs() <= RATE_EPSILON
            && (existing.max_burn - self.policy.max_burn_usd_per_hour).abs() <= RATE_EPSILON
        {
            return Ok(false);
        }
        self.db.insert_budget(
            plan_id,
            self.policy.budget_usd,
            self.policy.max_burn_usd_per_hour,
            now,
            baseline,
        )?;
        Ok(true)
    }

    fn mark_budget_committed(&self, plan_id: &str) {
        self.recorded_budgets
            .borrow_mut()
            .insert(plan_id.to_string());
    }

    fn own_burn_reason(&self, plan_id: &str, own_live: f64, limit: f64) -> String {
        format!(
            "plan {plan_id} spends {own_live:.2} USD per hour in the ledger, above its maximum {limit:.2}"
        )
    }

    fn account_burn_reason(
        &self,
        current: f64,
        effective: f64,
        plan_id: Option<&str>,
        plan_cap: f64,
        credit: f64,
    ) -> String {
        let who = match plan_id {
            Some(id) => format!("plan {id} {plan_cap:.2}"),
            None => format!("this plan {plan_cap:.2}"),
        };
        if credit > 0.0 {
            format!(
                "the account spends {current:.2} USD per hour, above the effective burn limit {effective:.2} \
                 ({who} + concurrent plans {credit:.2})"
            )
        } else if let Some(id) = plan_id {
            format!(
                "the account spends {current:.2} USD per hour, above plan {id}'s maximum {plan_cap:.2}"
            )
        } else {
            format!(
                "the account spends {current:.2} USD per hour, above this plan's maximum {plan_cap:.2}"
            )
        }
    }

    fn now(&self) -> i64 {
        (self.now)()
    }

    fn latch(&self, kind: HaltKind, reason: &str) -> Result<()> {
        log(format!("SPEND HALT ({kind}): {reason}"));
        Ok(self.db.latch_halt(kind, reason, self.now())?)
    }

    /// If `error` is an HTTP 401 from Runpod, latch [`HaltKind::Key`] in the state database and return the
    /// formatted reason.
    fn latch_if_unauthorized(&self, error: &RunpodError, what: &str) -> Result<Option<String>> {
        if !is_unauthorized(error) {
            return Ok(None);
        }
        let reason = format!(
            "Runpod answered 401 on {what}: {}",
            format_error_chain(error)
        );
        self.latch(HaltKind::Key, &reason)?;
        Ok(Some(reason))
    }

    fn halted_refusal(&self) -> Result<SpendRefusal> {
        Ok(SpendRefusal::Halted(self.db.spend_halts()?))
    }

    fn refuse_if_halted(&self) -> Result<()> {
        let halts = self.db.spend_halts()?;
        if halts.is_empty() {
            Ok(())
        } else {
            Err(SpendRefusal::Halted(halts).into())
        }
    }

    fn catalog_price(&self, spec: &CreateSpec<'_>) -> Result<f64> {
        let catalog: GpuCatalog = match self.rp.gpu_catalog() {
            Ok(catalog) => catalog,
            Err(e) => {
                if self.latch_if_unauthorized(&e, "gpu catalog")?.is_some() {
                    return Err(self.halted_refusal()?.into());
                }
                return Err(SpendError::Context {
                    operation: "gpu catalog for the budget",
                    source: e,
                });
            }
        };
        match catalog.price(spec.gpu_type_id, spec.cloud_type, spec.gpu_count) {
            CatalogPrice::PerHour(price) => Ok(price),
            CatalogPrice::Unlisted | CatalogPrice::NotOffered => {
                Err(SpendRefusal::NoCatalogPrice {
                    gpu: spec.gpu_type_id.to_string(),
                    cloud: spec.cloud_type.to_string(),
                }
                .into())
            }
        }
    }

    fn check_breakers(&self, plan: &str, now: i64) -> Result<Result<(), SpendRefusal>> {
        let per_plan = self.db.spend_creates_of_plan(plan)?;
        let per_hour = self.db.spend_creates_since(now - 3600)?;
        let tripped = if per_plan >= self.limits.max_creates_per_plan {
            Some(format!(
                "plan {plan} already made {per_plan} creates (limit {})",
                self.limits.max_creates_per_plan
            ))
        } else if per_hour >= self.limits.max_creates_per_hour {
            Some(format!(
                "{per_hour} creates in the last hour (limit {})",
                self.limits.max_creates_per_hour
            ))
        } else {
            None
        };
        match tripped {
            Some(why) => {
                self.latch(HaltKind::Breaker, &why)?;
                Ok(Err(SpendRefusal::Breaker(why)))
            }
            None => Ok(Ok(())),
        }
    }

    /// Read the account balance for a create: 401 latches `key` and refuses with `Halted`, 429 propagates after
    /// `RunPod` paused the client for `Retry-After`, and any other failure refuses with `BalanceUnreadable`.
    fn balance_for_create(&self) -> Result<BillingBalance> {
        match self.rp.balance() {
            Ok(balance) => Ok(balance),
            Err(e) => {
                if self.latch_if_unauthorized(&e, "balance")?.is_some() {
                    return Err(self.halted_refusal()?.into());
                }
                if is_rate_limited(&e) {
                    return Err(SpendError::Context {
                        operation: "balance for the reserve",
                        source: e,
                    });
                }
                Err(SpendRefusal::BalanceUnreadable(format_error_chain(&e)).into())
            }
        }
    }

    /// Read the account balance for a spending decision: 401 latches `key`, and any unreadable balance refuses
    /// the extension that needed it.
    fn balance_for_extension(&self) -> Result<BillingBalance, SpendRefusal> {
        match self.rp.balance() {
            Ok(balance) => Ok(balance),
            Err(e) => {
                if let Ok(Some(reason)) = self.latch_if_unauthorized(&e, "balance") {
                    let halts = self.db.spend_halts().unwrap_or_else(|_| {
                        vec![Halt {
                            kind: HaltKind::Key,
                            pod_id: None,
                            reason,
                            at: self.now(),
                        }]
                    });
                    return Err(SpendRefusal::Halted(halts));
                }
                Err(SpendRefusal::BalanceUnreadable(format_error_chain(&e)))
            }
        }
    }

    /// The checks that read the ledger (schema, halt, class, breakers, budget, reserve) and, when they pass, the
    /// intent insert, as one atomic step on the state database: two processes on one database cannot both pass
    /// the same room. `price` is what the new pod bills per hour, `balance` the account balance read just
    /// before.
    ///
    /// The intent is committed here, before the POST, with the pod's limit (`expires_at`). Until the create's
    /// outcome is known that stays committed against the budget and the reserve, and no other create of the class
    /// is sent.
    fn reserve(
        &self,
        spec: &CreateSpec<'_>,
        price: f64,
        balance: BillingBalance,
        spend_rate: SpendRate,
    ) -> Result<Result<(i64, bool), SpendRefusal>> {
        if !self.db.schema_is_current()? {
            return Ok(Err(SpendRefusal::SchemaChanged));
        }
        let now = self.now();
        let ttl_secs = self.effective_max_pod_age().as_secs() as i64;
        let expires_at = now + ttl_secs;
        let liability = price * ttl_secs as f64 / 3600.0;
        if let Err(refusal) =
            self.check_before_create(spec, price, liability, balance, spend_rate, now)?
        {
            return Ok(Err(refusal));
        }
        let inserted = self.ensure_budget_recorded(spec.run_id, now, Some((&balance, now)))?;
        self.db
            .upsert_plan_limit(spec.run_id, self.policy.max_burn_usd_per_hour, now)?;
        let cloud = spec.cloud_type.to_string();
        let intent = self.db.insert_intent(
            &NewIntent {
                plan_id: spec.run_id,
                class: spec.class,
                gpu: spec.gpu_type_id,
                cloud: &cloud,
                rate: price,
                expires_at,
            },
            now,
        )?;
        Ok(Ok((intent, inserted)))
    }

    /// The refusals of [`SpendGuard::reserve`]. An unresolved create of the class is the one error here: it is
    /// a wait, not a refusal, and nothing has been written when it is found.
    fn check_before_create(
        &self,
        spec: &CreateSpec<'_>,
        price: f64,
        liability: f64,
        balance: BillingBalance,
        spend_rate: SpendRate,
        now: i64,
    ) -> Result<Result<(), SpendRefusal>> {
        let halts = self.db.spend_halts()?;
        if !halts.is_empty() {
            return Ok(Err(SpendRefusal::Halted(halts)));
        }
        let open = self.db.open_intents()?;
        if let Some(intent) = open.iter().find(|intent| intent.class == spec.class) {
            return Err(CreateHold::Blocked { intent: intent.id }.into());
        }
        if let Err(refusal) = self.check_breakers(spec.run_id, now)? {
            return Ok(Err(refusal));
        }
        if let Err(refusal) = self.check_budget(spec.run_id, &open, liability, now)? {
            return Ok(Err(refusal));
        }
        let live = self.db.spend_live_pods()?;
        if let Err(refusal) = self.check_reserve(&live, &open, balance, liability, price, now) {
            return Ok(Err(refusal));
        }
        self.check_burn_before_create(spec.run_id, price, spend_rate)
    }

    /// Pre-create burn checks for `plan`:
    /// 1. `db_live_rate(plan) + price <= max_burn(self)` (refuses `OverBurnLimit`, or latches `Burn` if `plan` is
    ///    already burning past `max_burn(self)`),
    /// 2. `spendRate.current <= max_burn(self) + sum_{P != plan} min(db_live_rate(P), max_burn(P))` (latches `Burn`),
    /// 3. `spendRate.current + price <= spendRate.limit` when `spendRate.limit > 0`.
    fn check_burn_before_create(
        &self,
        plan: &str,
        price: f64,
        spend_rate: SpendRate,
    ) -> Result<Result<(), SpendRefusal>> {
        let burns = self.db.spend_plan_burns()?;
        let own_live = live_rate_of(&burns, plan);
        if own_live > self.policy.max_burn_usd_per_hour + RATE_EPSILON {
            let reason = self.own_burn_reason(plan, own_live, self.policy.max_burn_usd_per_hour);
            self.latch(HaltKind::Burn, &reason)?;
            return Ok(Err(self.halted_refusal()?));
        }
        if own_live + price > self.policy.max_burn_usd_per_hour + RATE_EPSILON {
            return Ok(Err(SpendRefusal::OverBurnLimit {
                limit: self.policy.max_burn_usd_per_hour,
                live: own_live,
                pod: price,
            }));
        }
        let credit = sibling_burn_credit(&burns, Some(plan));
        let effective = self.policy.max_burn_usd_per_hour + credit;
        if spend_rate.current > effective + RATE_EPSILON {
            let reason = self.account_burn_reason(
                spend_rate.current,
                effective,
                None,
                self.policy.max_burn_usd_per_hour,
                credit,
            );
            self.latch(HaltKind::Burn, &reason)?;
            return Ok(Err(self.halted_refusal()?));
        }
        if let Some(limit) = spend_rate.limit.filter(|&limit| limit > 0.0)
            && spend_rate.current + price > limit + RATE_EPSILON
        {
            return Ok(Err(SpendRefusal::OverAccountSpendLimit {
                limit,
                current: spend_rate.current,
                pod: price,
            }));
        }
        Ok(Ok(()))
    }

    /// Whether `plan`'s budget covers `added` USD on top of what its holder spans have billed and what its open
    /// holder spans and open creates may still bill. Once this invocation has recorded `plan` in `budgets`, the
    /// persisted `budgets` row is read as the authoritative ceiling.
    fn check_budget(
        &self,
        plan: &str,
        open: &[OpenIntent],
        added: f64,
        now: i64,
    ) -> Result<Result<(), SpendRefusal>> {
        let budget = if self.recorded_budgets.borrow().contains(plan) {
            self.db
                .latest_budget(plan)?
                .map(|row| row.budget_usd)
                .ok_or_else(|| SpendError::MissingPlanBudget {
                    plan_id: plan.to_string(),
                })?
        } else {
            self.policy.budget_usd
        };
        let mine = self.db.spend_holds(Some(plan), None)?;
        let spent: f64 = mine
            .iter()
            .map(|hold| hold.accrued(now))
            .fold(0.0, |total, cost| total + cost);
        let committed: f64 = mine
            .iter()
            .filter(|hold| hold.held_until.is_none() && hold.deleted_at.is_none())
            .map(|hold| hold.remaining_commitment(now))
            .chain(
                open.iter()
                    .filter(|intent| intent.plan_id == plan)
                    .map(OpenIntent::liability),
            )
            .fold(0.0, |total, cost| total + cost);
        Ok(if spent + committed + added > budget {
            Err(SpendRefusal::OverBudget {
                budget,
                spent,
                committed,
                pod: added,
            })
        } else {
            Ok(())
        })
    }

    /// Whether `balance`, less what every live pod and open create may still bill and `added` USD more, keeps the
    /// reserve that gathers and deletes them all, `added_rate` USD per hour of new pods included (`PREPAID` only).
    fn check_reserve(
        &self,
        live: &[LedgerPod],
        open: &[OpenIntent],
        balance: BillingBalance,
        added: f64,
        added_rate: f64,
        now: i64,
    ) -> Result<(), SpendRefusal> {
        check_reserve_with_limits(live, open, balance, added, added_rate, now, &self.limits)
    }

    /// Delete one ledger pod at Runpod and record it gone. A failed delete leaves it live in the ledger; 401
    /// latches `key`.
    fn delete_ledger_pod(&self, pod_id: &str) -> Result<()> {
        if let Err(e) = self.rp.delete_pod(pod_id) {
            let _ = self.latch_if_unauthorized(&e, "delete_pod");
            return Err(e.into());
        }
        Ok(self.db.pod_confirmed_deleted(pod_id, self.now())?)
    }

    /// After a plan drains, compare what the balance lost with what the ledger says was spent since the plan's
    /// first create (the balance recorded with its first `budgets` row), and latch a halt when they differ by more
    /// than the tolerance (`PREPAID`
    /// accounts only; `POSTPAID` accounts have no prepaid credit balance to diff). Runpod posts pod charges to the
    /// balance in steps about every five minutes, so an early read that falls short of `ledger - tolerance` (or a
    /// transient read failure) is retried up to [`SpendLimits::settle_window`]; an overspend past
    /// `ledger + tolerance` latches at once. Returns the two figures `(balance delta, ledger)`.
    ///
    /// The settlement is concluded once per plan: [`Db::conclude_spend_settlement`] records it, so the scheduler's
    /// drain reconcile skips a plan this client already settled (POOT-1739). A read that fails is not concluded, and
    /// a later caller may try again.
    pub(crate) fn settle(&self, plan_id: &str, clock: &dyn Clock) -> Result<(f64, f64)> {
        if self.db.spend_settlement_concluded(plan_id)? {
            return Ok((0.0, 0.0));
        }
        let started = clock.elapsed();
        let mut slept = Duration::ZERO;
        let mut logged_wait = false;
        loop {
            let step = match settle_step(self.db, &self.rp, plan_id, || self.now(), &self.limits) {
                Ok(step) => step,
                Err(SettleError::Other(e)) => return Err(e.into()),
                Err(SettleError::Balance(e)) => {
                    let waited = clock.elapsed().saturating_sub(started).max(slept);
                    let pause = self
                        .limits
                        .settle_poll
                        .min(self.limits.settle_window.saturating_sub(waited));
                    if is_unauthorized(&e) || waited >= self.limits.settle_window || pause.is_zero()
                    {
                        return Err(SpendError::Context {
                            operation: "balance after the drain",
                            source: e,
                        });
                    }
                    log(format!(
                        "  balance unreadable after the drain, retrying in {}s: {}",
                        pause.as_secs(),
                        format_error_chain(&e),
                    ));
                    clock.sleep(pause);
                    slept += pause;
                    continue;
                }
            };
            let Some(step) = step else {
                return Ok((0.0, 0.0));
            };
            match step {
                Reconciliation::Postpaid { ledger } => {
                    self.conclude_settlement(plan_id)?;
                    return Ok((0.0, ledger));
                }
                Reconciliation::Agreed { delta, ledger } => {
                    self.conclude_settlement(plan_id)?;
                    return Ok((delta, ledger));
                }
                Reconciliation::Over { delta, ledger, .. } => {
                    self.latch_mismatch(plan_id, &step)?;
                    return Ok((delta, ledger));
                }
                Reconciliation::Short { delta, ledger, .. } => {
                    let waited = clock.elapsed().saturating_sub(started).max(slept);
                    let pause = self
                        .limits
                        .settle_poll
                        .min(self.limits.settle_window.saturating_sub(waited));
                    if waited >= self.limits.settle_window || pause.is_zero() {
                        self.latch_mismatch(plan_id, &step)?;
                        return Ok((delta, ledger));
                    }
                    if !logged_wait {
                        log(format!(
                            "  balance fell {delta:.2} USD so far against {ledger:.2} USD in the ledger; \
                             waiting up to {}s for charges to post",
                            self.limits.settle_window.as_secs()
                        ));
                        logged_wait = true;
                    }
                    clock.sleep(pause);
                    slept += pause;
                }
            }
        }
    }

    /// Record `plan_id`'s settlement as concluded (design 5.5).
    fn conclude_settlement(&self, plan_id: &str) -> Result<()> {
        Ok(self.db.conclude_spend_settlement(plan_id, self.now())?)
    }

    /// Latch the `mismatch` halt `step` describes and conclude the settlement: one look per plan, even when it
    /// finds a halt. The latched reason names the plan, so `halt --list` says which one mismatched.
    fn latch_mismatch(&self, plan_id: &str, step: &Reconciliation) -> Result<()> {
        let reason = format!(
            "plan {plan_id}: {}",
            step.mismatch_reason()
                .expect("latch_mismatch is called only for a mismatched reconciliation")
        );
        self.latch(HaltKind::Mismatch, &reason)?;
        self.conclude_settlement(plan_id)
    }

    /// Admit a pool lease grant or mid-lease deadline extension on `pod_id` for `plan_id` up to `wanted_deadline`
    /// (capped at `max_age_at`), enforcing Invariant 4 (design 3, 4.5, 5.5, 5.6):
    /// 1. No halt latched (`halts` empty).
    /// 2. Live balance read succeeds (401 latches `key`, failure refuses with `BalanceUnreadable`).
    /// 3. `plan_id`'s billed spend + open commitment + new lease liability <= `plan_id`'s budget.
    /// 4. Account balance - total live liability (with new deadline) >= reserve (`PREPAID`).
    /// 5. `plan_id`'s live burn rate + this pod <= `max_burn_usd_per_hour`.
    ///
    /// On admission, atomically records `budgets`/`plan_limits`, updates `ledger.expires_at` to `admitted_deadline`,
    /// and switches `pod_holders` to `plan_id`. Returns the admitted deadline (unix seconds).
    pub(crate) fn admit_pool_deadline(
        &self,
        pod_id: &str,
        plan_id: &str,
        wanted_deadline: i64,
        max_age_at: i64,
    ) -> Result<Result<i64, SpendRefusal>> {
        let balance_at = self.now();
        let balance = match self.balance_for_extension() {
            Ok(b) => b,
            Err(refusal) => return Ok(Err(refusal)),
        };
        let outcome = self.db.spend_atomically_with::<_, SpendError>(|| {
            if !self.db.schema_is_current()? {
                return Ok(Err(SpendRefusal::SchemaChanged));
            }
            let halts = self.db.spend_halts()?;
            if !halts.is_empty() {
                return Ok(Err(SpendRefusal::Halted(halts)));
            }
            let live = self.db.spend_live_pods()?;
            let Some(pod) = live.iter().find(|p| p.pod_id == pod_id) else {
                return Ok(Err(SpendRefusal::NoPodPrice {
                    pod_id: pod_id.to_string(),
                }));
            };
            let now = self.now();
            let age_cap =
                (pod.created_at + self.limits.max_pod_age.as_secs() as i64).min(max_age_at);
            let target = wanted_deadline.min(age_cap);
            if now >= age_cap || target <= now {
                return Ok(Err(SpendRefusal::PodAgeExceeded {
                    pod_id: pod_id.to_string(),
                }));
            }
            let burns = self.db.spend_plan_burns()?;
            let own_live = live_rate_of(&burns, plan_id);
            let own = pod.holder == plan_id;
            let added_rate = if own { 0.0 } else { pod.price_per_hr };
            if own_live + added_rate > self.policy.max_burn_usd_per_hour + RATE_EPSILON {
                return Ok(Err(SpendRefusal::OverBurnLimit {
                    limit: self.policy.max_burn_usd_per_hour,
                    live: own_live,
                    pod: added_rate,
                }));
            }
            let open = self.db.open_intents()?;
            let delta_account_secs = (target - pod.expires_at).max(0);
            let added_account_usd = pod.price_per_hr * delta_account_secs as f64 / 3600.0;
            let added_plan_secs = if own {
                delta_account_secs
            } else {
                (target - now).max(0)
            };
            let added_plan_usd = pod.price_per_hr * added_plan_secs as f64 / 3600.0;
            if let Err(refusal) = self.check_budget(plan_id, &open, added_plan_usd, now)? {
                return Ok(Err(refusal));
            }
            if let Err(refusal) =
                self.check_reserve(&live, &open, balance, added_account_usd, 0.0, now)
            {
                return Ok(Err(refusal));
            }
            let inserted =
                self.ensure_budget_recorded(plan_id, now, Some((&balance, balance_at)))?;
            self.db
                .upsert_plan_limit(plan_id, self.policy.max_burn_usd_per_hour, now)?;
            self.db.spend_lease_pod(pod_id, plan_id, now, target)?;
            Ok(Ok((target, inserted)))
        })?;
        match outcome {
            Ok((target, inserted)) => {
                if inserted {
                    self.mark_budget_committed(plan_id);
                }
                Ok(Ok(target))
            }
            Err(refusal) => Ok(Err(refusal)),
        }
    }
}

impl PodCreate for SpendGuard<'_> {
    fn create_pod(&self, spec: &CreateSpec<'_>) -> Result<Pod> {
        self.refuse_if_halted()?;
        let gpu_id = normalize_gpu_type_id(spec.gpu_type_id);
        let cloud = spec.cloud_type.to_string();
        if let Some((until, reason)) = self.db.candidate_denial(gpu_id, &cloud, self.now())? {
            return Err(CandidateDenied {
                gpu: gpu_id.to_string(),
                cloud: spec.cloud_type,
                until,
                reason,
            }
            .into());
        }
        let price = self.catalog_price(spec)?;
        let balance = self.balance_for_create()?;
        let spend_rate = match self.rp.spend_rate() {
            Ok(rate) => rate,
            Err(e) => {
                if self.latch_if_unauthorized(&e, "account limits")?.is_some() {
                    return Err(self.halted_refusal()?.into());
                }
                return Err(SpendError::Context {
                    operation: "account limits for the burn check",
                    source: e,
                });
            }
        };
        let (intent, inserted_budget) = self
            .db
            .spend_atomically_with(|| self.reserve(spec, price, balance, spend_rate))??;
        if inserted_budget {
            self.mark_budget_committed(spec.run_id);
        }
        let pod = match self.rp.post_pod(spec, &spec.owner.intent_name(intent)) {
            Ok(pod) => pod,
            Err(e) => {
                let Some(refusal) = e
                    .create_error()
                    .filter(|answer| answer.refused_for_certain())
                else {
                    // Nothing says whether a pod was rented: the intent stays open.
                    return Err(CreateHold::Ambiguous {
                        intent,
                        cause: format_error_chain(&e),
                    }
                    .into());
                };
                let now = self.now();
                self.db.intent_refused(intent, now)?;
                if refusal.is_candidate_denied() {
                    self.db.record_candidate_denied(
                        gpu_id,
                        &cloud,
                        now + CANDIDATE_DENIED_SECS,
                        &refusal.body,
                    )?;
                } else if let Some(kind) = refusal_halt(refusal.status) {
                    self.latch(
                        kind,
                        &format!("Runpod answered {}: {}", refusal.status, refusal.body),
                    )?;
                }
                return Err(e.into());
            }
        };
        // A pod that cannot be recorded is as unaccounted for as an unanswered create: its intent is still
        // open, and the pod list finds it by name. Anything else would let the caller buy another.
        let record = |price_per_hr: f64| {
            self.db
                .intent_created(intent, &pod.id, price_per_hr, self.now())
                .map_err(|e| CreateHold::Ambiguous {
                    intent,
                    cause: format!(
                        "pod {} was rented but could not be recorded: {}",
                        pod.id,
                        format_error_chain(&e),
                    ),
                })
        };
        let Some(reported) = pod.cost_per_hr.filter(|cost| *cost > 0.0) else {
            // The ledger keeps the catalog price until the delete is confirmed, so the pod stays budgeted.
            record(price)?;
            self.latch(
                HaltKind::Price,
                &format!("the created pod {} reported no price", pod.id),
            )?;
            self.delete_ledger_pod(&pod.id)
                .map_err(|source| SpendError::DeletePricelessPod {
                    pod_id: pod.id.clone(),
                    source: Box::new(source),
                })?;
            return Err(SpendRefusal::NoPodPrice { pod_id: pod.id }.into());
        };
        record(reported)?;
        Ok(pod)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicI64, Ordering};

    use super::*;
    use crate::runpod::mock::{Mock, POD_WITH_PRICE, POD_WITHOUT_PRICE};
    use crate::runpod::{CloudType, RunPod};
    use crate::workflow::delete_reaping_ledger_pods;

    const POST: &str = "POST /v2/pods";
    /// Standard limits with room for the tests that are not about a breaker.
    fn roomy() -> SpendLimits {
        SpendLimits {
            max_creates_per_plan: 50,
            max_creates_per_hour: 50,
            ..SpendLimits::STANDARD
        }
    }

    #[derive(Clone)]
    struct TestClock(Arc<AtomicI64>);

    impl TestClock {
        fn new() -> TestClock {
            TestClock(Arc::new(AtomicI64::new(1_000_000)))
        }

        fn get(&self) -> i64 {
            self.0.load(Ordering::SeqCst)
        }

        fn set(&self, secs: i64) {
            self.0.store(secs, Ordering::SeqCst);
        }

        fn secs(&self) -> i64 {
            self.get() - 1_000_000
        }
    }

    impl crate::runpod::RateClock for TestClock {
        fn now_ms(&self) -> u64 {
            u64::try_from(self.secs().max(0)).unwrap_or(0) * 1000
        }

        fn sleep(&self, d: Duration) {
            let secs = i64::try_from(d.as_millis().div_ceil(1000)).unwrap_or(i64::MAX);
            self.0.fetch_add(secs.max(1), Ordering::SeqCst);
        }
    }

    const HOUR: i64 = 3600;

    const DELETE_POD_1: &str = "DELETE /v2/pods/pod-1";

    /// The plan: 5 USD, a burn limit of 3 USD per hour, pods that live at most 3 h. The 3090 costs 0.22 per hour
    /// in the mock, so one pod commits 0.66 USD and its gather window costs 0.11.
    fn policy() -> SpendPolicy {
        SpendPolicy {
            budget_usd: 5.0,
            max_burn_usd_per_hour: 3.0,
            max_pod_age: Duration::from_secs(3 * 3600),
        }
    }

    struct Rig {
        mock: Mock,
        db: Db,
        clock: TestClock,
    }

    impl Rig {
        fn new() -> Rig {
            Rig {
                mock: Mock::start(),
                db: Db::open(":memory:").unwrap(),
                clock: TestClock::new(),
            }
        }

        fn rp(&self) -> RunPod {
            RunPod::with_base_and_clock(
                "key".into(),
                self.mock.base.clone(),
                Arc::new(self.clock.clone()),
            )
            .unwrap()
        }

        fn guard(&self, policy: SpendPolicy, limits: SpendLimits) -> SpendGuard<'_> {
            let clock = self.clock.clone();
            SpendGuard::new(self.rp(), &self.db, policy, limits, move || clock.get())
        }

        fn create(&self, guard: &SpendGuard<'_>, run: &str) -> Result<Pod> {
            create_for(&self.db, guard, run, CLASS)
        }

        fn at(&self, secs: i64) {
            self.clock.set(1_000_000 + secs);
        }

        /// Delete a pod at the mock and record it gone, so accrual stops before a settle (what the
        /// guard's own `PodApi` delete did when it existed).
        fn delete_pod(&self, pod_id: &str) -> Result<()> {
            self.rp().delete_pod(pod_id)?;
            Ok(self.db.pod_confirmed_deleted(pod_id, self.clock.get())?)
        }

        fn open_ids(&self) -> Vec<i64> {
            self.db
                .open_intents()
                .unwrap()
                .iter()
                .map(|intent| intent.id)
                .collect()
        }
    }

    impl Clock for Rig {
        fn now(&self) -> crate::clock::Timestamp {
            crate::clock::Timestamp::from_secs(self.clock.secs())
        }

        fn monotonic(&self) -> crate::clock::Tick {
            crate::clock::Tick::from_secs(self.clock.secs().max(0) as u64)
        }

        fn sleep_until(&self, target: crate::clock::Tick) {
            let now = self.monotonic();
            let delta = target.saturating_duration_since(now).as_secs() as i64;
            if delta > 0 {
                self.clock.0.fetch_add(delta, Ordering::SeqCst);
            }
        }
    }

    const CLASS: &str = "NVIDIA GeForce RTX 3090";

    /// One 3090 create of plan `run` in GPU class `class`.
    fn create_for(db: &Db, guard: &SpendGuard<'_>, run: &str, class: &str) -> Result<Pod> {
        let owner = db.pod_owner_prefix().unwrap();
        let env = HashMap::new();
        guard.create_pod(&CreateSpec {
            owner: &owner,
            run_id: run,
            class,
            image: "img",
            gpu_type_id: "NVIDIA GeForce RTX 3090",
            cloud_type: CloudType::Community,
            gpu_count: 1,
            container_disk_gb: 10,
            ports: &["22/tcp"],
            env: &env,
            network_volume_id: None,
            data_center_ids: &[],
            min_cuda_version: None,
        })
    }

    fn hold(error: &SpendError) -> &CreateHold {
        match error {
            SpendError::Hold(hold) => hold,
            other => panic!("not a CreateHold: {other:#}"),
        }
    }

    fn problem(status: u16, detail: &str) -> (u16, String) {
        (
            status,
            format!(r#"{{"title":"t","status":{status},"detail":"{detail}"}}"#),
        )
    }

    fn refusal(error: &SpendError) -> &SpendRefusal {
        match error {
            SpendError::Refusal(refusal) => refusal,
            other => panic!("not a SpendRefusal: {other:#}"),
        }
    }

    /// A create below the reserve is refused before Runpod is asked to create anything; with the balance
    /// raised the same create goes through. The reserve is `balance - committed < margin + gather cost`.
    #[test]
    fn a_create_below_the_reserve_is_refused_and_one_above_it_is_not() {
        let rig = Rig::new();
        let guard = rig.guard(policy(), roomy());
        rig.mock.state.lock().unwrap().balance = Some(1.5);
        let error = rig.create(&guard, "run-1").unwrap_err();
        assert!(
            matches!(refusal(&error), SpendRefusal::BelowReserve { .. }),
            "{error:#}"
        );
        assert_eq!(rig.mock.count(POST), 0, "nothing was created");

        rig.mock.state.lock().unwrap().balance = Some(10.0);
        let pod = rig.create(&guard, "run-1").unwrap();
        assert_eq!(pod.id, "pod-1");
        assert_eq!(rig.mock.count(POST), 1);
        assert_eq!(
            rig.mock.count("GET /v2/billing/balance"),
            2,
            "read before each create"
        );
    }

    /// A balance that cannot be read refuses the create.
    #[test]
    fn an_unreadable_balance_refuses_the_create() {
        let rig = Rig::new();
        let guard = rig.guard(policy(), roomy());
        rig.mock.state.lock().unwrap().balance = None;
        let error = rig.create(&guard, "run-1").unwrap_err();
        assert!(
            matches!(refusal(&error), SpendRefusal::BalanceUnreadable(_)),
            "{error:#}"
        );
        assert_eq!(rig.mock.count(POST), 0);
    }

    /// A latched halt refuses every create without touching the network, from any process (the latch is a row in
    /// the state database), and only clearing the halt lifts it.
    #[test]
    fn a_latched_halt_refuses_the_create_until_a_human_clears_it() {
        let rig = Rig::new();
        let guard = rig.guard(policy(), roomy());
        rig.db
            .latch_halt(HaltKind::Drain, "a human said so", rig.clock.get())
            .unwrap();
        let error = rig.create(&guard, "run-1").unwrap_err();
        assert!(
            matches!(
                refusal(&error),
                SpendRefusal::Halted(halts) if halts.iter().any(|h| h.kind == HaltKind::Drain)
            ),
            "{error:#}"
        );
        assert!(
            rig.mock.requests().is_empty(),
            "the latch is checked before any request"
        );

        assert_eq!(
            rig.db
                .clear_halt_by_id(1, "human lifted", rig.clock.get())
                .unwrap(),
            ClearHaltOutcome::Cleared(HaltKind::Drain)
        );
        rig.create(&guard, "run-1").unwrap();
        assert_eq!(rig.mock.count(POST), 1);
    }

    /// `halt --list` has the whole history: a kind keeps the date of its first latch, every kind is kept beside the
    /// others, the strictest is the one reported, and clearing by id lifts only the named row and keeps its clear
    /// time and reason. Mutation: clear all rows instead of `WHERE id = ?1` and the remaining halts disappear.
    #[test]
    fn the_halt_history_keeps_cleared_halts() {
        let db = Db::open(":memory:").unwrap();
        db.latch_halt(HaltKind::Burn, "burn", 10).unwrap();
        db.latch_halt(HaltKind::Drain, "drain", 11).unwrap();
        db.latch_halt(HaltKind::Burn, "burn again", 11).unwrap();
        assert_eq!(db.spend_halt().unwrap().unwrap().kind, HaltKind::Burn);
        db.latch_halt(HaltKind::Now, "now", 12).unwrap();
        db.latch_halt(HaltKind::Now, "again", 13).unwrap();
        assert_eq!(db.spend_halt().unwrap().unwrap().kind, HaltKind::Now);
        assert_eq!(
            db.clear_halt_by_id(3, "lifted now", 20).unwrap(),
            ClearHaltOutcome::Cleared(HaltKind::Now)
        );
        assert_eq!(db.spend_halt().unwrap().unwrap().kind, HaltKind::Burn);
        assert_eq!(
            db.clear_halt_by_id(1, "lifted burn", 21).unwrap(),
            ClearHaltOutcome::Cleared(HaltKind::Burn)
        );
        assert_eq!(db.spend_halt().unwrap().unwrap().kind, HaltKind::Drain);
        assert_eq!(
            db.clear_halt_by_id(2, "lifted drain", 22).unwrap(),
            ClearHaltOutcome::Cleared(HaltKind::Drain)
        );
        assert!(db.spend_halt().unwrap().is_none());
        assert_eq!(
            db.clear_halt_by_id(2, "again", 23).unwrap(),
            ClearHaltOutcome::AlreadyCleared {
                cleared_at: 22,
                clear_reason: "lifted drain".to_string(),
            }
        );
        assert_eq!(
            db.clear_halt_by_id(99, "missing", 24).unwrap(),
            ClearHaltOutcome::NotFound
        );
        db.latch_halt(HaltKind::Drain, "later", 30).unwrap();
        let history: Vec<(HaltKind, i64, Option<i64>, Option<String>)> = db
            .halt_history()
            .unwrap()
            .into_iter()
            .map(|row| (row.halt.kind, row.halt.at, row.cleared_at, row.clear_reason))
            .collect();
        assert_eq!(
            history,
            [
                (HaltKind::Burn, 10, Some(21), Some("lifted burn".into())),
                (HaltKind::Drain, 11, Some(22), Some("lifted drain".into())),
                (HaltKind::Now, 12, Some(20), Some("lifted now".into())),
                (HaltKind::Drain, 30, None, None),
            ]
        );
    }

    /// The per-plan budget refuses a create whose worst case would pass it.
    #[test]
    fn the_plan_budget_refuses_the_pod_that_would_pass_it() {
        let rig = Rig::new();
        let guard = rig.guard(
            SpendPolicy {
                budget_usd: 1.0,
                ..policy()
            },
            roomy(),
        );
        rig.create(&guard, "run-1").unwrap();
        let error = rig.create(&guard, "run-1").unwrap_err();
        assert!(
            matches!(refusal(&error), SpendRefusal::OverBudget { .. }),
            "{error:#}"
        );
        assert_eq!(rig.mock.count(POST), 1, "the second pod was never created");
    }

    /// The creates-per-plan breaker trips on the next create, and tripping latches a halt.
    #[test]
    fn the_per_plan_breaker_trips_and_latches() {
        let rig = Rig::new();
        let guard = rig.guard(
            policy(),
            SpendLimits {
                max_creates_per_plan: 2,
                ..roomy()
            },
        );
        rig.mock.state.lock().unwrap().balance = Some(100.0);
        for _ in 0..2 {
            rig.create(&guard, "run-1").unwrap();
        }
        let error = rig.create(&guard, "run-1").unwrap_err();
        assert!(
            matches!(refusal(&error), SpendRefusal::Breaker(_)),
            "{error:#}"
        );
        assert_eq!(rig.mock.count(POST), 2);
        assert_eq!(
            rig.db.spend_halt().unwrap().unwrap().kind,
            HaltKind::Breaker
        );
    }

    /// The creates-per-hour breaker counts every plan together, and a create an hour later is not counted.
    #[test]
    fn the_per_hour_breaker_counts_all_plans_in_the_last_hour() {
        let rig = Rig::new();
        let guard = rig.guard(
            SpendPolicy {
                budget_usd: 100.0,
                ..policy()
            },
            SpendLimits {
                max_creates_per_hour: 2,
                ..roomy()
            },
        );
        rig.mock.state.lock().unwrap().balance = Some(100.0);
        rig.create(&guard, "run-1").unwrap();
        rig.create(&guard, "run-2").unwrap();
        let error = rig.create(&guard, "run-3").unwrap_err();
        assert!(
            matches!(refusal(&error), SpendRefusal::Breaker(_)),
            "{error:#}"
        );

        // An hour later the two creates have aged out of the window; a human lifts the latch.
        rig.clock.set(rig.clock.get() + HOUR + 1);
        rig.db
            .clear_halt_by_id(1, "breaker reviewed", rig.clock.get())
            .unwrap();
        rig.create(&guard, "run-3").unwrap();
    }

    /// A GPU the catalog does not price is refused before a create: a pod without a price cannot be budgeted.
    #[test]
    fn a_gpu_without_a_catalog_price_is_refused_before_the_create() {
        let rig = Rig::new();
        let guard = rig.guard(policy(), roomy());
        rig.mock.state.lock().unwrap().catalog_lists_gpu = false;
        let error = rig.create(&guard, "run-1").unwrap_err();
        assert!(
            matches!(refusal(&error), SpendRefusal::NoCatalogPrice { .. }),
            "{error:#}"
        );
        assert_eq!(rig.mock.count(POST), 0);
    }

    /// A pod whose create answer carries no price is deleted and refused, not kept unpriced, and it latches a
    /// `price` halt. Mutation: drop the latch and the halt assertion is red.
    #[test]
    fn a_created_pod_without_a_price_is_deleted_and_refused() {
        let rig = Rig::new();
        let guard = rig.guard(policy(), roomy());
        rig.mock.state.lock().unwrap().create = (201, POD_WITHOUT_PRICE.to_string());
        let error = rig.create(&guard, "run-1").unwrap_err();
        assert!(
            matches!(refusal(&error), SpendRefusal::NoPodPrice { .. }),
            "{error:#}"
        );
        assert_eq!(
            rig.mock.count(DELETE_POD_1),
            1,
            "the unpriced pod was deleted"
        );
        assert!(rig.db.spend_live_pods().unwrap().is_empty());
        assert_eq!(rig.db.spend_halt().unwrap().unwrap().kind, HaltKind::Price);
        assert!(rig.open_ids().is_empty(), "the outcome is known");
    }

    /// HTTP 402 latches an account-wide halt; the next create is refused without a request to create.
    #[test]
    fn a_402_latches_an_account_wide_halt() {
        let rig = Rig::new();
        let guard = rig.guard(policy(), roomy());
        rig.mock.state.lock().unwrap().create = (
            402,
            r#"{"title":"Payment Required","status":402,"detail":"insufficient balance"}"#.into(),
        );
        let error = rig.create(&guard, "run-1").unwrap_err();
        assert_eq!(error.create_error().unwrap().status, 402);
        assert_eq!(
            rig.db.spend_halt().unwrap().unwrap().kind,
            HaltKind::Payment
        );

        let error = rig.create(&guard, "run-1").unwrap_err();
        assert!(
            matches!(refusal(&error), SpendRefusal::Halted(_)),
            "{error:#}"
        );
        assert_eq!(
            rig.mock.count(POST),
            1,
            "only the first create reached Runpod"
        );
    }

    /// A definite refusal from Runpod does not count against the breakers: nothing was rented.
    #[test]
    fn a_refused_create_does_not_count_against_the_breaker() {
        let rig = Rig::new();
        let guard = rig.guard(
            policy(),
            SpendLimits {
                max_creates_per_plan: 1,
                ..roomy()
            },
        );
        rig.mock.state.lock().unwrap().create = (
            400,
            r#"{"title":"Bad Request","status":400,"detail":"no instances available with the requested specifications"}"#.into(),
        );
        for _ in 0..3 {
            let error = rig.create(&guard, "run-1").unwrap_err();
            assert!(error.create_error().is_some(), "{error:#}");
        }
        assert!(rig.db.spend_halt().unwrap().is_none());
    }

    /// A spend rate above the plan's maximum burn latches a halt; below it nothing happens.
    /// A pod is deleted once it is older than the maximum age, and not before.
    /// Hard stop: a latched halt stops creates at once, gives live pods the gather window, then deletes them.
    /// `halt --now` skips the window, `halt --drain` never deletes.
    /// Rent a pod as `run` and fence it `reaping` so the next reconcile pass attempts to delete it.
    fn rent_expired_warm(rig: &Rig, guard: &SpendGuard<'_>, run: &str) -> String {
        let pod = create_for(&rig.db, guard, run, run).unwrap();
        rig.db
            .create_pod_record(&pod.id, CLASS, "COMMUNITY", Some(0.22), "img")
            .unwrap();
        rig.db.fence_pod_reaping(&pod.id).unwrap();
        pod.id
    }

    /// The timer's pass with every delete refused: what latches a `teardown` halt.
    fn fail_the_expired_deletes(rig: &Rig) {
        delete_reaping_ledger_pods(&rig.db, rig.clock.get(), |id| {
            Err(anyhow::anyhow!("delete_pod {id} failed (500): refused"))
        })
        .unwrap_err();
    }

    /// Every pod that could not be deleted is on record, once, however often the pass tries it again. Mutations:
    /// one `teardown` row for all pods and the second pod is not recorded; one row per attempt and the second pass
    /// adds two.
    #[test]
    fn every_stuck_pod_is_recorded_once() {
        let rig = Rig::new();
        let guard = rig.guard(policy(), roomy());
        let first = rent_expired_warm(&rig, &guard, "exec-a");
        let second = rent_expired_warm(&rig, &guard, "exec-b");

        fail_the_expired_deletes(&rig);
        rig.clock.set(rig.clock.get() + 600);
        fail_the_expired_deletes(&rig);

        let reasons: Vec<String> = rig
            .db
            .halt_history()
            .unwrap()
            .into_iter()
            .map(|row| row.halt.reason)
            .collect();
        assert_eq!(reasons.len(), 2, "{reasons:?}");
        for (pod, reason) in [first, second].iter().zip(&reasons) {
            assert!(reason.contains(pod.as_str()), "{reason}");
        }
    }

    /// After a drain the balance delta must match the ledger; a mismatch latches a halt. A plan's settlement is
    /// concluded once (POOT-1739), so the second `settle` below is the client/scheduler double-settle no-op, and
    /// a second plan in the same database settles on its own baseline and latches.
    ///
    /// Mutation shown RED and restored GREEN on POOT-1739: conclude any settlement key instead of this plan's
    /// (`spend_settlement_concluded` matches the prefix) -> `called Option::unwrap() on a None value` at the
    /// final `spend_halt()` (run-2 is wrongly treated as concluded).
    #[test]
    fn a_balance_delta_that_misses_the_ledger_latches_a_halt() {
        let rig = Rig::new();
        let guard = rig.guard(policy(), roomy());
        rig.create(&guard, "run-1").unwrap(); // reads balance 10.0 first
        rig.clock.set(rig.clock.get() + HOUR);
        rig.mock.state.lock().unwrap().balance = Some(9.78); // the 0.22 the pod accrued
        let (delta, ledger) = guard.settle("run-1", &rig).unwrap();
        assert!((delta - 0.22).abs() < 1e-9 && (ledger - 0.22).abs() < 1e-9);
        assert!(
            rig.db.spend_halt().unwrap().is_none(),
            "a matching delta latches nothing"
        );

        // A second call is the drain path's double-settle no-op: the odd balance below is never read.
        let reads = rig.mock.count("GET /v2/billing/balance");
        rig.mock.state.lock().unwrap().balance = Some(7.0);
        assert_eq!(guard.settle("run-1", &rig).unwrap(), (0.0, 0.0));
        assert_eq!(
            rig.mock.count("GET /v2/billing/balance"),
            reads,
            "the concluded settlement is not re-read"
        );
        assert!(rig.db.spend_halt().unwrap().is_none());

        // A second plan in the same database, with its own baseline, sees a real mismatch and latches one
        // `mismatch` halt: the first plan's conclusion does not suppress it.
        rig.mock.state.lock().unwrap().balance = Some(9.78);
        rig.create(&guard, "run-2").unwrap();
        rig.mock.state.lock().unwrap().balance = Some(6.78); // 3 USD vanished
        guard.settle("run-2", &rig).unwrap();
        let halt = rig.db.spend_halt().unwrap().unwrap();
        assert_eq!(halt.kind, HaltKind::Mismatch);
        assert!(
            halt.reason.contains("the balance fell by 3.00 USD"),
            "{}",
            halt.reason
        );
        assert!(
            halt.reason.starts_with("plan run-2: "),
            "the latched reason names the plan: {}",
            halt.reason
        );
    }

    /// POOT-1739: a plan `run` settled is not settled a second time. The client's `settle` concludes the plan in
    /// `state_meta`, so the scheduler's one reading is skipped entirely - no balance read, and a later account
    /// spend cannot latch a false `mismatch` against it.
    ///
    /// Mutation shown RED and restored GREEN on POOT-1739: skip the concluded check in `settle` -> `assertion
    /// left == right failed: the second settle returns without a figure / left: (10.0, 0.22) / right: (0.0,
    /// 0.0)`.
    #[test]
    fn a_plan_settled_by_the_client_is_not_settled_twice() {
        let rig = Rig::new();
        let guard = rig.guard(policy(), roomy());
        rig.create(&guard, "run-1").unwrap();
        rig.clock.set(rig.clock.get() + HOUR);
        rig.mock.state.lock().unwrap().balance = Some(9.78);
        guard.settle("run-1", &rig).unwrap();
        assert!(rig.db.spend_settlement_concluded("run-1").unwrap());

        let reads = rig.mock.count("GET /v2/billing/balance");
        rig.mock.state.lock().unwrap().balance = Some(0.0);
        assert_eq!(
            guard.settle("run-1", &rig).unwrap(),
            (0.0, 0.0),
            "the second settle returns without a figure"
        );
        assert_eq!(
            rig.mock.count("GET /v2/billing/balance"),
            reads,
            "the second settle reads no balance"
        );
        assert!(
            rig.db.spend_halts().unwrap().is_empty(),
            "the second settle latches nothing: {:?}",
            rig.db.spend_halts().unwrap()
        );
    }

    /// POOT-1672 (acceptance 1): Runpod posts pod charges to the balance in steps about every five minutes, and
    /// the final step can land several minutes after the pod is deleted. A mock whose balance sits flat for 280 s
    /// after teardown before posting the run's tail settles without latching a halt, and stops polling once the
    /// step lands. Mutation: set `settle_window` to zero (one immediate read) and a `mismatch` halt is latched.
    #[test]
    fn a_late_posting_balance_settles_without_a_halt() {
        let rig = Rig::new();
        let mock_clock = rig.clock.clone();
        {
            let mut state = rig.mock.state.lock().unwrap();
            state.gpu_price = 8.76;
            state.on_balance = Some(Box::new(move || {
                // Steps every ~5m 05s, final step 280 s (4.67 min) after teardown at 728 s.
                Some(match mock_clock.secs() {
                    ..305 => 50.0,
                    305..610 => 50.0 - 0.74,
                    610..1008 => 50.0 - 1.19,
                    _ => 50.0 - 1.77,
                })
            }));
        }
        let guard = rig.guard(
            SpendPolicy {
                budget_usd: 20.0,
                max_burn_usd_per_hour: 10.0,
                max_pod_age: Duration::from_secs(HOUR as u64),
            },
            roomy(),
        );

        let pod = rig.create(&guard, "run-1").unwrap();
        rig.at(728);
        rig.delete_pod(&pod.id).unwrap();
        let (delta, ledger) = guard.settle("run-1", &rig).unwrap();

        assert!(
            rig.db.spend_halt().unwrap().is_none(),
            "late posting inside the window must not latch: {:?}",
            rig.db.spend_halt().unwrap()
        );
        assert!((delta - 1.77).abs() < 1e-9, "{delta}");
        assert!((ledger - 8.76 * 728.0 / 3600.0).abs() < 1e-9, "{ledger}");
        assert_eq!(rig.clock.secs(), 728 + 285, "stopped once the step posted");
        rig.create(&guard, "run-2")
            .expect("the next run is admitted");
    }

    /// POOT-1672 (acceptance 2): a real mismatch still latches a human-cleared `mismatch` halt:
    /// - an immediate overspend above `ledger + tolerance` latches at once without waiting,
    /// - a late-posting step that overspends past `ledger + tolerance` latches as soon as it lands, and
    /// - an undercount whose missing charge still has not posted after `settle_window` latches when the window
    ///   ends.
    #[test]
    fn a_real_balance_mismatch_still_latches_a_human_cleared_halt() {
        let run_case = |balance_at: Box<dyn FnMut(i64) -> f64 + Send>| {
            let rig = Rig::new();
            let mock_clock = rig.clock.clone();
            {
                let mut state = rig.mock.state.lock().unwrap();
                state.gpu_price = 8.76;
                let mut balance_at = balance_at;
                state.on_balance = Some(Box::new(move || Some(balance_at(mock_clock.secs()))));
            }
            let guard = rig.guard(
                SpendPolicy {
                    budget_usd: 25.0,
                    max_burn_usd_per_hour: 10.0,
                    max_pod_age: Duration::from_secs(HOUR as u64),
                },
                roomy(),
            );
            let pod = rig.create(&guard, "run-1").unwrap();
            rig.at(728);
            rig.delete_pod(&pod.id).unwrap();
            let (delta, ledger) = guard.settle("run-1", &rig).unwrap();
            let reads = rig.mock.count("GET /v2/billing/balance");
            let halt = rig.db.spend_halt().unwrap();
            let next = rig.create(&guard, "run-2");
            let cleared_admits = if halt.is_some() {
                rig.db
                    .clear_halt_by_id(1, "mismatch reviewed", rig.clock.get())
                    .unwrap();
                rig.create(&guard, "run-2").is_ok()
            } else {
                false
            };
            (
                delta,
                ledger,
                rig.clock.secs(),
                reads,
                halt,
                next,
                cleared_admits,
            )
        };

        // 1. Immediate overspend: balance fell by 3.00 USD against 1.77 USD in the ledger.
        let (delta, _, ended_at, reads, halt, next, cleared_admits) =
            run_case(Box::new(|t| if t == 0 { 50.0 } else { 50.0 - 3.00 }));
        assert!((delta - 3.00).abs() < 1e-9);
        assert_eq!(ended_at, 728, "overspend latches without waiting");
        assert_eq!(
            reads, 2,
            "one read at create, one at settle, one refused before network"
        );
        assert_eq!(halt.unwrap().kind, HaltKind::Mismatch);
        assert!(matches!(
            refusal(&next.unwrap_err()),
            SpendRefusal::Halted(halts) if halts.iter().any(|h| h.kind == HaltKind::Mismatch)
        ));
        assert!(cleared_admits, "human clear lifts the latch");

        // 2. Late overspend: initial read undercounts (1.19), then the 80 s step drops total fall to 2.60 USD.
        let (delta, _, ended_at, _, halt, next, _) = run_case(Box::new(|t| match t {
            0 => 50.0,
            ..808 => 50.0 - 1.19,
            _ => 50.0 - 2.60,
        }));
        assert!((delta - 2.60).abs() < 1e-9);
        assert_eq!(
            ended_at,
            728 + 90,
            "stops as soon as the overspend step posts"
        );
        assert_eq!(halt.unwrap().kind, HaltKind::Mismatch);
        assert!(matches!(
            refusal(&next.unwrap_err()),
            SpendRefusal::Halted(halts) if halts.iter().any(|h| h.kind == HaltKind::Mismatch)
        ));

        // 3. Missing charge never posts inside `settle_window` (only after it): bounded wait, then latches.
        let window = SpendLimits::STANDARD.settle_window.as_secs() as i64;
        let (delta, _, ended_at, _, halt, next, _) = run_case(Box::new(move |t| match t {
            0 => 50.0,
            _ if t <= 728 + window => 50.0 - 1.19,
            _ => 50.0 - 1.77,
        }));
        assert!((delta - 1.19).abs() < 1e-9);
        assert_eq!(ended_at, 728 + window, "waited up to the bound and stopped");
        assert_eq!(halt.unwrap().kind, HaltKind::Mismatch);
        assert!(matches!(
            refusal(&next.unwrap_err()),
            SpendRefusal::Halted(halts) if halts.iter().any(|h| h.kind == HaltKind::Mismatch)
        ));
    }

    /// POOT-1672 review (Finding 2): `settle` polls up to 33 times across `settle_window`, so a transient 503 on
    /// `GET /v2/billing/balance` must retry within the window instead of discarding the first balance, while an
    /// outage across the whole window returns `Err` at the bound without latching a false `mismatch` halt.
    #[test]
    fn a_transient_balance_outage_during_settle_retries_within_the_window() {
        let policy = SpendPolicy {
            budget_usd: 25.0,
            max_burn_usd_per_hour: 10.0,
            max_pod_age: Duration::from_secs(HOUR as u64),
        };

        // 1. Transient 503 on the first settle poll and again mid-poll, then the step lands inside tolerance.
        let rig = Rig::new();
        let mock_clock = rig.clock.clone();
        {
            let mut state = rig.mock.state.lock().unwrap();
            state.gpu_price = 8.76;
            state.on_balance = Some(Box::new(move || match mock_clock.secs() {
                0 => Some(50.0),
                728 | 803 => None,
                ..1008 => Some(50.0 - 1.19),
                _ => Some(50.0 - 1.77),
            }));
        }
        let guard = rig.guard(policy, roomy());
        let pod = rig.create(&guard, "run-1").unwrap();
        rig.at(728);
        rig.delete_pod(&pod.id).unwrap();
        let (delta, ledger) = guard.settle("run-1", &rig).unwrap();
        assert!((delta - 1.77).abs() < 1e-9);
        assert!((ledger - 8.76 * 728.0 / 3600.0).abs() < 1e-9);
        assert_eq!(rig.clock.secs(), 728 + 285);
        assert!(rig.db.spend_halt().unwrap().is_none());

        // 2. Transient 503 mid-poll followed by an overspend still latches `HaltKind::Mismatch`.
        let rig = Rig::new();
        let mock_clock = rig.clock.clone();
        {
            let mut state = rig.mock.state.lock().unwrap();
            state.gpu_price = 8.76;
            state.on_balance = Some(Box::new(move || match mock_clock.secs() {
                0 => Some(50.0),
                728 => Some(50.0 - 1.19),
                743 => None,
                _ => Some(50.0 - 2.60),
            }));
        }
        let guard = rig.guard(policy, roomy());
        let pod = rig.create(&guard, "run-1").unwrap();
        rig.at(728);
        rig.delete_pod(&pod.id).unwrap();
        let (delta, _) = guard.settle("run-1", &rig).unwrap();
        assert!((delta - 2.60).abs() < 1e-9);
        assert_eq!(rig.clock.secs(), 728 + 30);
        assert_eq!(
            rig.db.spend_halt().unwrap().unwrap().kind,
            HaltKind::Mismatch
        );

        // 3. Persistent 503 across the rest of `settle_window`: stops at the bound with `Err` and no false latch.
        let window = SpendLimits::STANDARD.settle_window.as_secs() as i64;
        for initial_read_ok in [false, true] {
            let rig = Rig::new();
            let mock_clock = rig.clock.clone();
            {
                let mut state = rig.mock.state.lock().unwrap();
                state.gpu_price = 8.76;
                state.on_balance = Some(Box::new(move || match mock_clock.secs() {
                    0 => Some(50.0),
                    728 if initial_read_ok => Some(50.0 - 1.19),
                    _ => None,
                }));
            }
            let guard = rig.guard(policy, roomy());
            let pod = rig.create(&guard, "run-1").unwrap();
            rig.at(728);
            rig.delete_pod(&pod.id).unwrap();
            let err = guard.settle("run-1", &rig).unwrap_err();
            assert!(
                format!("{err:#}").contains("balance after the drain"),
                "{err:#}"
            );
            assert_eq!(rig.clock.secs(), 728 + window, "waited up to settle_window");
            assert!(
                rig.db.spend_halt().unwrap().is_none(),
                "unreadable balance must not latch a false mismatch halt"
            );
        }
    }

    /// SC-006 (design 5.7): a 5xx, a 504, an unreadable 201 and no answer at all each prove nothing, so the
    /// intent stays open with its liability committed and blocks every create of its class - one POST was
    /// sent, not two. Mutation: count a 500 in `refused_for_certain` and the first case closes the intent and
    /// sends a second POST.
    #[test]
    fn an_answer_that_proves_nothing_keeps_the_intent_open_and_blocks_the_class() {
        let answers: [(&str, Option<(u16, String)>); 4] = [
            (
                "500",
                Some(problem(
                    500,
                    "There are no instances available with the requested specifications",
                )),
            ),
            ("504", Some((504, "<html>gateway timeout</html>".into()))),
            ("unreadable 201", Some((201, "{\"id\":".into()))),
            ("no answer", None),
        ];
        for (case, answer) in answers {
            let rig = Rig::new();
            {
                let mut state = rig.mock.state.lock().unwrap();
                state.balance = Some(50.0);
                match answer {
                    Some(answer) => state.next_creates.push_back(answer),
                    None => state.drop_create = true,
                }
            }
            let guard = rig.guard(policy(), roomy());
            let error = rig.create(&guard, "run-1").unwrap_err();
            assert!(
                matches!(hold(&error), CreateHold::Ambiguous { intent: 1, .. }),
                "{case}: {error:#}"
            );
            assert_eq!(rig.open_ids(), [1], "{case}");
            assert!(
                rig.db.spend_halts().unwrap().is_empty(),
                "{case}: an unknown outcome latches no halt"
            );

            rig.mock.state.lock().unwrap().drop_create = false;
            let error = rig.create(&guard, "run-1").unwrap_err();
            assert!(
                matches!(hold(&error), CreateHold::Blocked { intent: 1 }),
                "{case}: {error:#}"
            );
            let error = rig.create(&guard, "run-2").unwrap_err();
            assert!(
                matches!(hold(&error), CreateHold::Blocked { intent: 1 }),
                "{case}: another plan of the class waits too: {error:#}"
            );
            assert_eq!(rig.mock.count(POST), 1, "{case}");
        }
    }

    /// An open intent's liability (its price over the maximum pod age) stays committed against the account's
    /// reserve for a create of another class, which is not blocked, and it stays in the guard's ledger
    /// (`settle` counts unresolved creates, design 5.5). Mutations: drop the open intents from `committed`, or
    /// from `settle`'s ledger, and the row below goes red.
    #[test]
    fn an_open_intent_stays_committed_while_it_is_unresolved() {
        let rig = Rig::new();
        let guard = rig.guard(policy(), roomy());
        // Room for one 0.66 pod plus the reserve, not for two.
        rig.mock.state.lock().unwrap().balance = Some(2.0);
        rig.mock.state.lock().unwrap().drop_create = true;
        rig.create(&guard, "run-1").unwrap_err();
        assert_eq!(rig.db.open_intents().unwrap()[0].liability(), 0.22 * 3.0);

        rig.mock.state.lock().unwrap().drop_create = false;
        let error = create_for(&rig.db, &guard, "run-2", "NVIDIA A40").unwrap_err();
        assert!(
            matches!(refusal(&error), SpendRefusal::BelowReserve { committed, .. } if (*committed - 1.32).abs() < 1e-9),
            "0.66 stays committed beside the new 0.66: {error:#}"
        );
        assert_eq!(rig.mock.count(POST), 1);

        // Four hours on, the unresolved create has accrued, and `settle` counts it without a pod list.
        rig.at(4 * HOUR);
        let (_, ledger) = guard.settle("run-1", &rig).unwrap();
        assert!(
            (ledger - 0.66).abs() < 1e-9,
            "the unresolved create must be in the ledger: {ledger}"
        );
    }

    /// POOT-1683 (design 6.1): a 403 skips that `(gpu, cloud)` candidate for [`CANDIDATE_DENIED_SECS`] while
    /// keeping every other candidate available, latches no halt and closes the intent refused (so the run does
    /// not fail outright: the engine simply tries the next candidate). Mutations: drop `record_candidate_denied`
    /// or the `candidate_denial` check before the POST, and the second create sends the denied candidate again
    /// (the `count(POST)` assertion goes red).
    #[test]
    fn a_403_skips_that_gpu_and_cloud_for_24h_and_never_fails_the_run_outright() {
        let rig = Rig::new();
        {
            let mut state = rig.mock.state.lock().unwrap();
            state.balance = Some(100.0);
            state.create = problem(403, "datacenter access denied");
        }
        let guard = rig.guard(policy(), roomy());
        let gpu = normalize_gpu_type_id("NVIDIA GeForce RTX 3090");
        let community = CloudType::Community.to_string();

        let error = rig.create(&guard, "run-1").unwrap_err();
        assert_eq!(
            error.create_error().map(|e| e.status),
            Some(403),
            "{error:#}"
        );
        assert!(rig.open_ids().is_empty(), "the intent is closed refused");
        assert!(
            rig.db.spend_halts().unwrap().is_empty(),
            "403 latches no halt: the candidate is skipped, nothing is broken"
        );
        let until = rig.clock.get() + CANDIDATE_DENIED_SECS;
        let denial = rig
            .db
            .candidate_denial(gpu, &community, rig.clock.get())
            .unwrap()
            .expect("the denial must be recorded");
        assert_eq!(denial.0, until, "the candidate is denied for 24 h");
        assert!(
            denial.1.contains("datacenter access denied"),
            "the refusal's text is why: {}",
            denial.1
        );

        // Inside the window nothing is sent for the denied candidate, and another cloud is still available.
        let error = rig.create(&guard, "run-2").unwrap_err();
        assert!(
            matches!(error, SpendError::CandidateDenied(_)),
            "expected the local skip, got: {error:#}"
        );
        assert_eq!(
            rig.mock.count(POST),
            1,
            "the denied candidate was POSTed again"
        );
        rig.mock.state.lock().unwrap().create = (201, POD_WITH_PRICE.to_string());
        create_on(&rig.db, &guard, "run-3", CloudType::Secure)
            .expect("another cloud is still available");
        assert_eq!(rig.mock.count(POST), 2, "another cloud is not skipped");

        rig.at(CANDIDATE_DENIED_SECS - 1);
        let error = rig.create(&guard, "run-4").unwrap_err();
        assert!(
            matches!(error, SpendError::CandidateDenied(_)),
            "still inside the 24 h window: {error:#}"
        );
        assert_eq!(rig.mock.count(POST), 2);

        rig.at(CANDIDATE_DENIED_SECS + 1);
        assert!(
            rig.db
                .candidate_denial(gpu, &community, rig.clock.get())
                .unwrap()
                .is_none(),
            "the denial expires after 24 h"
        );
        rig.create(&guard, "run-5").unwrap();
        assert_eq!(
            rig.mock.count(POST),
            3,
            "after the window the candidate is tried again"
        );
    }

    /// One `CreateSpec` on any cloud (the shared helper is pinned to COMMUNITY).
    fn create_on(db: &Db, guard: &SpendGuard<'_>, run: &str, cloud: CloudType) -> Result<Pod> {
        let owner = db.pod_owner_prefix().unwrap();
        let env = HashMap::new();
        guard.create_pod(&CreateSpec {
            owner: &owner,
            run_id: run,
            class: CLASS,
            image: "img",
            gpu_type_id: "NVIDIA GeForce RTX 3090",
            cloud_type: cloud,
            gpu_count: 1,
            container_disk_gb: 10,
            ports: &["22/tcp"],
            env: &env,
            network_volume_id: None,
            data_center_ids: &[],
            min_cuda_version: None,
        })
    }
}
