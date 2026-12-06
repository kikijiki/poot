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
//! plan. Each pod also records who holds it and over which span (`pod_holders`): the creating plan holds it from
//! the create until another run claims it, and every admitted claim closes the open span at the claim time and
//! opens the claimant's. When a claim's wanted end (`now + max_pod_age`) is later than the pod's limit, the claim
//! moves the limit and is admitted like spending: no halt latched, the claiming plan's budget covers what the
//! claim gives it, and the balance keeps the reserve. Every claim also requires the claiming plan's live rate
//! with the pod to stay within its `max_burn_usd_per_hour` and records that cap in `plan_limits`. A claim never
//! moves the limit earlier, and neither a pod past it nor one the ledger does not hold is claimed. Both per-plan
//! budgets and [`SpendGuard::settle`] count pod spend by holder span.
//!
//! [`SpendGuard::tick`] checks the plan's own live rate against `max_burn_usd_per_hour` and `spendRate.current`
//! against `max_burn(self) + sum_{P != self} min(db_live_rate(P), max_burn(P))` (unrecorded holders get zero
//! credit, so outside spend slack is never multiplied across concurrent plans), resolves due intents, deletes pods
//! past their limit and runs the hard stop of the latched halts that have one ([`PodStop`]): creates stopped, a
//! bounded time to gather (none for `halt --now`), then every live pod deleted. [`SpendGuard::settle`] compares
//! the balance delta with the ledger once work is drained, waiting up to a bounded posting window when a lagging
//! billing step leaves the delta short of the ledger.
//!
//! Design: POOT-ADR-0121, design sections 5.5 to 5.7.

use std::cell::{Cell, RefCell};
use std::collections::HashSet;
use std::sync::{Arc, Mutex, mpsc};
use std::thread::JoinHandle;
use std::time::Duration;

use anyhow::{Context, Result};

use super::intents::{CreateHold, is_due, resolve_intents};
use super::{
    BillingBalance, BillingMode, CatalogPrice, CloudType, CreateError, CreateSpec, GpuCatalog, Pod,
    RunPod, SpendRate, is_rate_limited, is_unauthorized, normalize_gpu_type_id,
};
use crate::clock::Clock;
use crate::db::{
    ClaimAdmission, ClaimRefused, ClearHaltOutcome, Db, Halt, HaltKind, IntentOutcome, LedgerPod,
    NewIntent, OnClaimCommitted, OpenIntent, PlanBurn, PodClaim, PodStop,
};
use crate::logging::log;
use crate::workflow::{PodApi, PodCreate};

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

/// Which plan(s) a [`SpendGuard`] and its [`Ticker`] enforce burn limits for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum PlanScope {
    /// Dead-owner resumable sweep candidate id(s) before `resolve_run` (empty until seeded or bound).
    Candidates(Vec<String>),
    /// Single bound plan id once `bind_plan`, `admit_claim`, or `create_pod` commits.
    Bound(String),
}

impl Default for PlanScope {
    fn default() -> Self {
        PlanScope::Candidates(Vec::new())
    }
}

/// Shared plan scope of a [`SpendGuard`] and its [`Ticker`].
pub(crate) type SharedPlan = Arc<Mutex<PlanScope>>;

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
    plan: SharedPlan,
    /// Plans for which this guard invocation has already inserted a row in `budgets`.
    recorded_budgets: RefCell<HashSet<String>>,
    /// The balance first read when this guard committed a create or admitted a pod claim, and the unix second it
    /// was read at: the baseline of [`SpendGuard::settle`].
    baseline: Cell<Option<(BillingBalance, i64)>>,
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
                let why = format!("Runpod answered 401 on balance: {e:#}");
                log(format!("SPEND HALT ({}): {why}", HaltKind::Key));
                db.latch_halt(HaltKind::Key, &why, now)?;
                return Err(SpendRefusal::Halted(db.spend_halts()?).into());
            }
            return Err(SpendRefusal::BalanceUnreadable(format!("{e:#}")).into());
        }
    };
    db.spend_atomically(|| {
        let live = db.spend_live_pods()?;
        let open = db.open_intents()?;
        check_reserve_with_limits(&live, &open, balance, 0.0, 0.0, now, &SpendLimits::STANDARD)
            .map_err(anyhow::Error::new)?;
        db.clear_halt_by_id(id, reason, now)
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
            plan: Arc::new(Mutex::new(PlanScope::default())),
            recorded_budgets: RefCell::new(HashSet::new()),
            baseline: Cell::new(None),
        }
    }

    fn effective_max_pod_age(&self) -> Duration {
        self.policy.max_pod_age.min(self.limits.max_pod_age)
    }

    fn ensure_budget_recorded(&self, plan_id: &str, now: i64) -> Result<bool> {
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
        )?;
        Ok(true)
    }

    fn mark_budget_committed(&self, plan_id: &str) {
        self.recorded_budgets
            .borrow_mut()
            .insert(plan_id.to_string());
    }

    /// Shared handle to this guard's plan scope, so a [`Ticker`] started alongside it sees candidate and bound
    /// plan scope updates as soon as they are set.
    pub(crate) fn shared_plan(&self) -> SharedPlan {
        Arc::clone(&self.plan)
    }

    /// Seed `SharedPlan` in memory with dead-owner resumable candidate run id(s) before `resolve_open_intents` and
    /// `resolve_run`, without writing `plan_limits` in SQLite (so a refused resume leaves stored `plan_limits`
    /// untouched). Replaced by [`PlanScope::Bound`] once `admit_claim`, `create_pod`, or [`SpendGuard::bind_plan`]
    /// commits.
    pub(crate) fn seed_candidates(&self, candidates: Vec<String>) {
        *self.plan.lock().unwrap() = PlanScope::Candidates(candidates);
    }

    /// Bind this guard (and any [`Ticker`] sharing its plan handle) to `plan_id` and persist its invocation row
    /// in `budgets` plus its `max_burn` in `plan_limits`.
    pub(crate) fn bind_plan(&self, plan_id: &str) -> Result<()> {
        let inserted = self.db.spend_atomically(|| {
            let now = self.now();
            let inserted = self.ensure_budget_recorded(plan_id, now)?;
            self.db
                .upsert_plan_limit(plan_id, self.policy.max_burn_usd_per_hour, now)?;
            Ok(inserted)
        })?;
        if inserted {
            self.mark_budget_committed(plan_id);
        }
        self.remember_plan(plan_id);
        Ok(())
    }

    fn remember_plan(&self, plan_id: &str) {
        *self.plan.lock().unwrap() = PlanScope::Bound(plan_id.to_string());
    }

    fn current_scope(&self) -> PlanScope {
        self.plan.lock().unwrap().clone()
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

    fn candidates_effective_burn<'b>(
        &self,
        burns: &'b [PlanBurn],
        candidates: &[String],
    ) -> (f64, Option<&'b str>, f64, f64) {
        let self_cap = self.policy.max_burn_usd_per_hour;
        let total_credit = sibling_burn_credit(burns, None);
        burns
            .iter()
            .filter(|b| candidates.contains(&b.plan_id))
            .map(|b| {
                let adoptable = b.live_rate <= self_cap + RATE_EPSILON;
                let candidate_cap = if adoptable {
                    self_cap
                } else {
                    b.max_burn.max(self_cap)
                };
                let own_credit = plan_burn_credit(b);
                let effective = candidate_cap + total_credit - own_credit;
                let plan_id =
                    (!adoptable && candidate_cap > self_cap).then_some(b.plan_id.as_str());
                (
                    effective,
                    plan_id,
                    candidate_cap,
                    (total_credit - own_credit).max(0.0),
                )
            })
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .unwrap_or((self_cap + total_credit, None, self_cap, total_credit))
    }

    fn now(&self) -> i64 {
        (self.now)()
    }

    fn latch(&self, kind: HaltKind, reason: &str) -> Result<()> {
        log(format!("SPEND HALT ({kind}): {reason}"));
        self.db.latch_halt(kind, reason, self.now())
    }

    /// If `error` is an HTTP 401 from Runpod, latch [`HaltKind::Key`] in the state database and return the
    /// formatted reason.
    fn latch_if_unauthorized(&self, error: &anyhow::Error, what: &str) -> Result<Option<String>> {
        if !is_unauthorized(error) {
            return Ok(None);
        }
        let reason = format!("Runpod answered 401 on {what}: {error:#}");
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
                return Err(e).context("gpu catalog for the budget");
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
                    return Err(e).context("balance for the reserve");
                }
                Err(SpendRefusal::BalanceUnreadable(format!("{e:#}")).into())
            }
        }
    }

    /// Read the account balance for a pod claim: 401 latches `key`, and any unreadable balance refuses an
    /// extending claim.
    fn balance_for_claim(&self) -> Result<BillingBalance, SpendRefusal> {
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
                Err(SpendRefusal::BalanceUnreadable(format!("{e:#}")))
            }
        }
    }

    /// Record `(balance, at)` as the baseline of [`SpendGuard::settle`] if this guard has none yet.
    fn record_baseline(&self, balance: BillingBalance, at: i64) {
        self.baseline
            .set(self.baseline.get().or(Some((balance, at))));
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
        let inserted = self.ensure_budget_recorded(spec.run_id, now)?;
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
                .ok_or_else(|| anyhow::anyhow!("plan {plan} has no recorded row in `budgets`"))?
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

    /// The spend half of a claim of a pod another process left, run inside the claim's transaction. The claiming
    /// plan holds the pod for its maximum pod age from now, capped at `pod.created_at + limits.max_pod_age`. When
    /// that is past the pod's limit the claim extends it, a spending decision (POOT-ADR-0121): refused under a
    /// latched halt, when the plan's budget does not cover what the claim gives it, or when the balance would not
    /// keep the reserve; admitted, the limit moves. Every admitted claim closes the previous holder's span at
    /// `now` and opens `claim.run_id`'s span so later budget checks and [`SpendGuard::settle`] count the pod by
    /// holder. `balance` was read at `balance_at` before the transaction.
    fn admit_claim<'s>(
        &'s self,
        claim: &PodClaim<'_>,
        balance: Result<BillingBalance, SpendRefusal>,
        balance_at: i64,
    ) -> Result<Result<OnClaimCommitted<'s>, ClaimRefused>> {
        if !self.db.schema_is_current()? {
            return Ok(Err(ClaimRefused::Spend(SpendRefusal::SchemaChanged)));
        }
        let live = self.db.spend_live_pods()?;
        let Some(pod) = live.iter().find(|pod| pod.pod_id == claim.pod_id) else {
            return Ok(Err(ClaimRefused::Unrecorded));
        };
        let now = self.now();
        let age_cap = pod.created_at + self.limits.max_pod_age.as_secs() as i64;
        if now >= pod.expires_at || now >= age_cap {
            return Ok(Err(ClaimRefused::PastLimit));
        }
        let burns = self.db.spend_plan_burns()?;
        let own_live = live_rate_of(&burns, claim.run_id);
        let own = pod.holder == claim.run_id;
        let added_rate = if own { 0.0 } else { pod.price_per_hr };
        if own_live + added_rate > self.policy.max_burn_usd_per_hour + RATE_EPSILON {
            return Ok(Err(ClaimRefused::Spend(SpendRefusal::OverBurnLimit {
                limit: self.policy.max_burn_usd_per_hour,
                live: own_live,
                pod: added_rate,
            })));
        }
        let until = (now + self.effective_max_pod_age().as_secs() as i64).min(age_cap);
        if until > pod.expires_at {
            let halts = self.db.spend_halts()?;
            if !halts.is_empty() {
                return Ok(Err(ClaimRefused::Spend(SpendRefusal::Halted(halts))));
            }
            let open = self.db.open_intents()?;
            let costs = |from: i64| pod.price_per_hr * (until - from) as f64 / 3600.0;
            // The account's commitments already count the pod up to its limit, and its rate.
            let added = costs(pod.expires_at);
            // So does the budget of the plan that currently holds it (a resumed run's own pod); any other plan has
            // no open commitment on the pod, and takes it for all the time from now.
            let new_to_plan = if own { added } else { costs(now) };
            if let Err(refusal) = self.check_budget(claim.run_id, &open, new_to_plan, now)? {
                return Ok(Err(ClaimRefused::Spend(refusal)));
            }
            let reserve = balance
                .as_ref()
                .map_err(Clone::clone)
                .and_then(|&balance| self.check_reserve(&live, &open, balance, added, 0.0, now));
            if let Err(refusal) = reserve {
                return Ok(Err(ClaimRefused::Spend(refusal)));
            }
        }
        let inserted = self.ensure_budget_recorded(claim.run_id, now)?;
        self.db
            .upsert_plan_limit(claim.run_id, self.policy.max_burn_usd_per_hour, now)?;
        self.db
            .spend_claim_pod(claim.pod_id, claim.run_id, now, until)?;
        let plan_id = claim.run_id.to_string();
        let recorded = balance.ok();
        Ok(Ok(Box::new(move || {
            if inserted {
                self.mark_budget_committed(&plan_id);
            }
            self.remember_plan(&plan_id);
            if let Some(balance) = recorded {
                self.record_baseline(balance, balance_at);
            }
        })))
    }

    /// Delete one ledger pod at Runpod and record it gone. A failed delete leaves it live in the ledger; 401
    /// latches `key`.
    fn delete_ledger_pod(&self, pod_id: &str) -> Result<()> {
        if let Err(e) = self.rp.delete_pod(pod_id) {
            let _ = self.latch_if_unauthorized(&e, "delete_pod");
            return Err(e);
        }
        self.db.pod_confirmed_deleted(pod_id, self.now())
    }

    /// One look at the account, called from the provisioning and sweep loops: latch a halt above the maximum burn,
    /// resolve due create intents, delete pods past their limit, and run the hard stop of any latched halt that
    /// has one ([`PodStop`]).
    pub(crate) fn tick(&self) -> Result<()> {
        let now = self.now();
        let spend_rate = match self.rp.spend_rate() {
            Ok(rate) => Ok(rate),
            Err(e) => {
                self.latch_if_unauthorized(&e, "account limits")?;
                log(format!("  spend rate unreadable this tick: {e:#}"));
                Err(e)
            }
        };
        let scope = self.current_scope();
        let burns = self.db.spend_plan_burns()?;
        match &scope {
            PlanScope::Bound(plan_id) => {
                let own_live = live_rate_of(&burns, plan_id);
                if own_live > self.policy.max_burn_usd_per_hour + RATE_EPSILON {
                    self.latch(
                        HaltKind::Burn,
                        &self.own_burn_reason(plan_id, own_live, self.policy.max_burn_usd_per_hour),
                    )?;
                } else if let Ok(spend_rate) = spend_rate {
                    let credit = sibling_burn_credit(&burns, Some(plan_id));
                    let effective = self.policy.max_burn_usd_per_hour + credit;
                    if spend_rate.current > effective + RATE_EPSILON {
                        self.latch(
                            HaltKind::Burn,
                            &self.account_burn_reason(
                                spend_rate.current,
                                effective,
                                None,
                                self.policy.max_burn_usd_per_hour,
                                credit,
                            ),
                        )?;
                    }
                }
            }
            PlanScope::Candidates(candidates) => {
                let over_cap = burns
                    .iter()
                    .filter(|b| candidates.contains(&b.plan_id))
                    .find_map(|b| {
                        let cap = if b.max_burn > 0.0 {
                            b.max_burn
                        } else {
                            self.policy.max_burn_usd_per_hour
                        };
                        (b.live_rate > cap + RATE_EPSILON).then_some((b, cap))
                    });
                if let Some((b, cap)) = over_cap {
                    self.latch(
                        HaltKind::Burn,
                        &self.own_burn_reason(&b.plan_id, b.live_rate, cap),
                    )?;
                } else if let Ok(spend_rate) = spend_rate {
                    let (effective, plan_id, plan_cap, credit) =
                        self.candidates_effective_burn(&burns, candidates);
                    if spend_rate.current > effective + RATE_EPSILON {
                        self.latch(
                            HaltKind::Burn,
                            &self.account_burn_reason(
                                spend_rate.current,
                                effective,
                                plan_id,
                                plan_cap,
                                credit,
                            ),
                        )?;
                    }
                }
            }
        }
        let gathered_after = self.limits.gather_window.as_secs() as i64;
        let hard_stop = self
            .db
            .spend_halts()?
            .iter()
            .any(|halt| match halt.kind.pod_stop() {
                PodStop::Never => false,
                PodStop::AfterGather => now >= halt.at + gathered_after,
                PodStop::AtOnce => true,
            });
        self.resolve_due_intents()?;
        let (pods, reaping) = self.pods_to_delete(hard_stop)?;
        for pod in pods {
            let pod_id = pod.pod_id;
            let why = if hard_stop {
                "the halt's gather window is over"
            } else if reaping.contains(&pod_id) {
                "its create resolved after its run ended or its intent closed absent, with no pod-side TTL"
            } else {
                "it passed the time it may live to"
            };
            log(format!("  deleting pod {pod_id}: {why}"));
            if let Err(e) = self.delete_ledger_pod(&pod_id) {
                log(format!(
                    "  pod {pod_id} was not deleted and may still be billing: {e:#}"
                ));
            }
        }
        Ok(())
    }

    /// The live pods a tick deletes: all of them on a hard stop, else those past their own limit or marked
    /// `reaping` (an `absent` intent's late pod or an un-TTL'd pod whose creator already died or ended). Read
    /// under the write lock a claim moves a limit under, with the time read inside it, so a claim in flight is
    /// either seen or reads a later time and finds the pod past its limit.
    fn pods_to_delete(&self, hard_stop: bool) -> Result<(Vec<LedgerPod>, HashSet<String>)> {
        self.db.spend_atomically(|| {
            let now = self.now();
            let reaping = self.db.reaping_pod_ids()?;
            let mut pods = self.db.spend_live_pods()?;
            pods.retain(|pod| hard_stop || now >= pod.expires_at || reaping.contains(&pod.pod_id));
            Ok((pods, reaping))
        })
    }

    /// Read Runpod's list when an open intent is old enough to be judged by it (or when an intent closed
    /// `absent` could still materialize a late pod), and judge them. The list is dated by the clock read just
    /// before its request: an earlier reading would date it back, and two lists of one moment would pass for two
    /// spaced observations. A list that fails changes nothing: the intents stay open and their classes blocked.
    fn resolve_due_intents(&self) -> Result<()> {
        let open = self.db.open_intents()?;
        let absent = self.db.absent_intents()?;
        let listed_at = self.now();
        if !open.iter().any(|intent| is_due(intent, listed_at)) && absent.is_empty() {
            return Ok(());
        }
        match self.rp.list_pods() {
            Ok(listed) => resolve_intents(self.db, &listed, listed_at),
            Err(e) => {
                self.latch_if_unauthorized(&e, "list_pods")?;
                log(format!(
                    "  unresolved creates stay open, the pod list failed: {e:#}"
                ));
                Ok(())
            }
        }
    }

    /// After a plan drains, compare what the balance lost with what the ledger says was spent since this guard's
    /// first create or admitted claim, and latch a halt when they differ by more than the tolerance (`PREPAID`
    /// accounts only; `POSTPAID` accounts have no prepaid credit balance to diff). Runpod posts pod charges to the
    /// balance in steps about every five minutes, so an early read that falls short of `ledger - tolerance` (or a
    /// transient read failure) is retried up to [`SpendLimits::settle_window`]; an overspend past
    /// `ledger + tolerance` latches at once. Returns the two figures `(balance delta, ledger)`.
    pub(crate) fn settle(&self, clock: &dyn Clock) -> Result<(f64, f64)> {
        let Some((first, since)) = self.baseline.get() else {
            return Ok((0.0, 0.0));
        };
        if first.mode == BillingMode::Postpaid {
            return Ok((0.0, self.db.ledger_spend_since(since, self.now())?));
        }
        let started = clock.elapsed();
        let mut slept = Duration::ZERO;
        let mut logged_wait = false;
        let (delta, ledger, tolerance) = loop {
            let result = self.rp.balance();
            let waited = clock.elapsed().saturating_sub(started).max(slept);
            let pause = self
                .limits
                .settle_poll
                .min(self.limits.settle_window.saturating_sub(waited));
            let last = match result {
                Ok(last) => last,
                Err(e) => {
                    if self.latch_if_unauthorized(&e, "balance")?.is_some() {
                        return Err(e).context("balance after the drain");
                    }
                    if waited >= self.limits.settle_window || pause.is_zero() {
                        return Err(e).context("balance after the drain");
                    }
                    log(format!(
                        "  balance unreadable after the drain, retrying in {}s: {e:#}",
                        pause.as_secs()
                    ));
                    clock.sleep(pause);
                    slept += pause;
                    continue;
                }
            };
            let now = self.now();
            if last.mode == BillingMode::Postpaid {
                return Ok((0.0, self.db.ledger_spend_since(since, now)?));
            }
            let delta = first.amount - last.amount;
            let ledger = self.db.ledger_spend_since(since, now)?;
            let tolerance =
                (ledger * self.limits.settle_tolerance).max(self.limits.settle_floor_usd);
            if ledger - delta <= tolerance || waited >= self.limits.settle_window || pause.is_zero()
            {
                break (delta, ledger, tolerance);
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
        };
        if (delta - ledger).abs() > tolerance {
            self.latch(
                HaltKind::Mismatch,
                &format!(
                    "the balance fell by {delta:.2} USD but the ledger accounts for {ledger:.2} (tolerance {tolerance:.2})"
                ),
            )?;
        }
        Ok((delta, ledger))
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
        let balance = match self.balance_for_claim() {
            Ok(b) => b,
            Err(refusal) => return Ok(Err(refusal)),
        };
        let outcome = self.db.spend_atomically(|| {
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
            let inserted = self.ensure_budget_recorded(plan_id, now)?;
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
                self.remember_plan(plan_id);
                self.record_baseline(balance, balance_at);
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
        let read_at = self.now();
        let balance = self.balance_for_create()?;
        let spend_rate = match self.rp.spend_rate() {
            Ok(rate) => rate,
            Err(e) => {
                if self.latch_if_unauthorized(&e, "account limits")?.is_some() {
                    return Err(self.halted_refusal()?.into());
                }
                return Err(e).context("account limits for the burn check");
            }
        };
        let (intent, inserted_budget) = self
            .db
            .spend_atomically(|| self.reserve(spec, price, balance, spend_rate))?
            .map_err(anyhow::Error::new)?;
        if inserted_budget {
            self.mark_budget_committed(spec.run_id);
        }
        self.remember_plan(spec.run_id);
        self.record_baseline(balance, read_at);
        let pod = match self.rp.post_pod(spec, &spec.owner.intent_name(intent)) {
            Ok(pod) => pod,
            Err(e) => {
                let Some(refusal) = e
                    .downcast_ref::<CreateError>()
                    .filter(|answer| answer.refused_for_certain())
                else {
                    // Nothing says whether a pod was rented: the intent stays open.
                    return Err(CreateHold::Ambiguous {
                        intent,
                        cause: format!("{e:#}"),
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
                return Err(e);
            }
        };
        // A pod that cannot be recorded is as unaccounted for as an unanswered create: its intent is still
        // open, and the pod list finds it by name. Anything else would let the caller buy another.
        let record = |price_per_hr: f64| {
            self.db
                .intent_created(intent, &pod.id, price_per_hr, self.now())
                .map_err(|e| CreateHold::Ambiguous {
                    intent,
                    cause: format!("pod {} was rented but could not be recorded: {e:#}", pod.id),
                })
        };
        let Some(reported) = pod.cost_per_hr.filter(|cost| *cost > 0.0) else {
            // The ledger keeps the catalog price until the delete is confirmed, so the pod stays budgeted.
            record(price)?;
            self.latch(
                HaltKind::Price,
                &format!("the created pod {} reported no price", pod.id),
            )?;
            self.delete_ledger_pod(&pod.id).with_context(|| {
                format!(
                    "pod {} reported no price and could not be deleted; it may be billing",
                    pod.id
                )
            })?;
            return Err(SpendRefusal::NoPodPrice { pod_id: pod.id }.into());
        };
        record(reported)?;
        Ok(pod)
    }

    fn tick(&self) -> Result<()> {
        SpendGuard::tick(self)
    }

    fn intent_outcome(&self, intent: i64) -> Result<IntentOutcome> {
        self.resolve_due_intents()?;
        self.db.intent_outcome(intent)
    }

    fn claim_admission(&self) -> ClaimAdmission<'_> {
        // The network read happens before the claim's transaction, never inside it.
        let balance_at = self.now();
        let balance = self.balance_for_claim();
        Box::new(move |claim| self.admit_claim(claim, balance, balance_at))
    }
}

impl PodApi for SpendGuard<'_> {
    fn get_pod(&self, id: &str) -> Result<Pod> {
        self.rp.get_pod(id).inspect_err(|e| {
            let _ = self.latch_if_unauthorized(e, "get_pod");
        })
    }
    fn list_pods(&self) -> Result<Vec<Pod>> {
        self.rp.list_pods().inspect_err(|e| {
            let _ = self.latch_if_unauthorized(e, "list_pods");
        })
    }
    fn gpu_catalog(&self) -> Result<GpuCatalog> {
        self.rp.gpu_catalog().inspect_err(|e| {
            let _ = self.latch_if_unauthorized(e, "gpu catalog");
        })
    }
    fn delete_pod(&self, id: &str) -> Result<()> {
        self.delete_ledger_pod(id)
    }
}

/// How often the [`Ticker`] looks at the account while a command runs: well inside the gather window and the
/// minute-level granularity of Runpod's spend rate.
pub(crate) const TICK_INTERVAL: Duration = Duration::from_secs(60);

/// A background thread that calls [`SpendGuard::tick`] every `interval` until it is dropped, so the burn latch, the
/// delete of pods past their limit and the hard stop of a latched halt keep running while the main thread is blocked in a
/// long command (`exec`'s `--cmd`, a model download). It builds its own guard over its own state database
/// connection and API client: the main guard is not `Sync`.
pub(crate) struct Ticker {
    stop: Option<mpsc::Sender<()>>,
    handle: Option<JoinHandle<()>>,
}

impl Ticker {
    /// `state_db` must be a file path: the thread opens its own connection, so `":memory:"` would give it a
    /// private empty database (only tests that never read the ledger could use that).
    pub(crate) fn start(
        state_db: String,
        rp: RunPod,
        policy: SpendPolicy,
        limits: SpendLimits,
        plan: SharedPlan,
        interval: Duration,
        now: impl Fn() -> i64 + Send + 'static,
    ) -> Ticker {
        let (stop, stopped) = mpsc::channel::<()>();
        let handle = std::thread::spawn(move || {
            let db = match Db::open(&state_db) {
                Ok(db) => db,
                Err(e) => {
                    log(format!(
                        "spend ticker could not open the state database: {e:#}"
                    ));
                    return;
                }
            };
            let mut guard = SpendGuard::new(rp, &db, policy, limits, now);
            guard.plan = plan;
            // Anything but a timeout (the sender dropped) ends the thread.
            while let Err(mpsc::RecvTimeoutError::Timeout) = stopped.recv_timeout(interval) {
                if let Err(e) = guard.tick() {
                    log(format!("spend tick failed: {e:#}"));
                }
            }
        });
        Ticker {
            stop: Some(stop),
            handle: Some(handle),
        }
    }
}

impl Drop for Ticker {
    fn drop(&mut self) {
        drop(self.stop.take());
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicI64, Ordering};

    use super::*;
    use crate::clock::SystemClock;
    use crate::db::Run;
    use crate::runpod::intents::{MISS_SPACING_SECS, RESOLVE_AFTER_SECS};
    use crate::runpod::mock::{Mock, POD_WITHOUT_PRICE, pod_page};
    use crate::runpod::{CloudType, RunPod};
    use crate::workflow::{delete_reaping_ledger_pods, halt_now, record_gone_pods};

    const POST: &str = "POST /v2/pods";
    const LIST: &str = "GET /v2/pods";
    const DELETE_POD_1: &str = "DELETE /v2/pods/pod-1";
    const HOUR: i64 = 3600;

    /// The plan: 5 USD, a burn limit of 3 USD per hour, pods that live at most 3 h. The 3090 costs 0.22 per hour
    /// in the mock, so one pod commits 0.66 USD and its gather window costs 0.11.
    fn policy() -> SpendPolicy {
        SpendPolicy {
            budget_usd: 5.0,
            max_burn_usd_per_hour: 3.0,
            max_pod_age: Duration::from_secs(3 * 3600),
        }
    }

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

        /// The pod name of create intent `intent`.
        fn name(&self, intent: i64) -> String {
            self.db.pod_owner_prefix().unwrap().intent_name(intent)
        }

        fn open_ids(&self) -> Vec<i64> {
            self.db
                .open_intents()
                .unwrap()
                .iter()
                .map(|intent| intent.id)
                .collect()
        }

        fn live_pod_ids(&self) -> Vec<String> {
            self.db
                .spend_live_pods()
                .unwrap()
                .into_iter()
                .map(|pod| pod.pod_id)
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

    fn hold(error: &anyhow::Error) -> &CreateHold {
        error
            .downcast_ref::<CreateHold>()
            .unwrap_or_else(|| panic!("not a CreateHold: {error:#}"))
    }

    fn problem(status: u16, detail: &str) -> (u16, String) {
        (
            status,
            format!(r#"{{"title":"t","status":{status},"detail":"{detail}"}}"#),
        )
    }

    fn refusal(error: &anyhow::Error) -> &SpendRefusal {
        error
            .downcast_ref::<SpendRefusal>()
            .unwrap_or_else(|| panic!("not a SpendRefusal: {error:#}"))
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
    /// the state database), and only `clear_halt` lifts it.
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
        assert_eq!(error.downcast_ref::<CreateError>().unwrap().status, 402);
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
            assert!(error.downcast_ref::<CreateError>().is_some(), "{error:#}");
        }
        assert!(rig.db.spend_halt().unwrap().is_none());
    }

    /// A spend rate above the plan's maximum burn latches a halt; below it nothing happens.
    #[test]
    fn a_spend_rate_above_the_maximum_burn_latches_a_halt() {
        let rig = Rig::new();
        let guard = rig.guard(policy(), roomy());
        rig.mock.state.lock().unwrap().spend_rate = 2.9;
        guard.tick().unwrap();
        assert!(rig.db.spend_halt().unwrap().is_none());

        rig.mock.state.lock().unwrap().spend_rate = 3.1;
        guard.tick().unwrap();
        assert_eq!(rig.db.spend_halt().unwrap().unwrap().kind, HaltKind::Burn);
        let error = rig.create(&guard, "run-1").unwrap_err();
        assert!(
            matches!(refusal(&error), SpendRefusal::Halted(_)),
            "{error:#}"
        );
    }

    /// A pod is deleted once it is older than the maximum age, and not before.
    #[test]
    fn a_pod_past_its_maximum_age_is_deleted() {
        let rig = Rig::new();
        let guard = rig.guard(policy(), roomy());
        rig.create(&guard, "run-1").unwrap();
        rig.clock.set(rig.clock.get() + 3 * HOUR - 1);
        guard.tick().unwrap();
        assert_eq!(rig.mock.count(DELETE_POD_1), 0);
        rig.clock.set(rig.clock.get() + 1);
        guard.tick().unwrap();
        assert_eq!(rig.mock.count(DELETE_POD_1), 1);
        assert!(rig.db.spend_live_pods().unwrap().is_empty());
    }

    /// Hard stop: a latched halt stops creates at once, gives live pods the gather window, then deletes them.
    /// `halt --now` skips the window, `halt --drain` never deletes.
    #[test]
    fn a_latched_halt_gathers_for_the_window_then_deletes() {
        let rig = Rig::new();
        let guard = rig.guard(policy(), roomy());
        rig.create(&guard, "run-1").unwrap();
        rig.mock.state.lock().unwrap().spend_rate = 9.0;
        guard.tick().unwrap(); // latches Burn
        let window = SpendLimits::STANDARD.gather_window.as_secs() as i64;
        rig.clock.set(rig.clock.get() + window - 1);
        guard.tick().unwrap();
        assert_eq!(rig.mock.count(DELETE_POD_1), 0, "still gathering");
        rig.clock.set(rig.clock.get() + 1);
        guard.tick().unwrap();
        assert_eq!(rig.mock.count(DELETE_POD_1), 1, "the window is over");

        let rig = Rig::new();
        let guard = rig.guard(policy(), roomy());
        rig.create(&guard, "run-1").unwrap();
        rig.db
            .latch_halt(HaltKind::Drain, "drain", rig.clock.get())
            .unwrap();
        rig.clock.set(rig.clock.get() + 2 * HOUR);
        guard.tick().unwrap();
        assert_eq!(rig.mock.count(DELETE_POD_1), 0, "a drain never deletes");
        rig.db
            .latch_halt(HaltKind::Now, "now", rig.clock.get())
            .unwrap();
        guard.tick().unwrap();
        assert_eq!(rig.mock.count(DELETE_POD_1), 1, "now deletes at once");
    }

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

    fn latched_kinds(db: &Db) -> Vec<HaltKind> {
        db.halt_history()
            .unwrap()
            .into_iter()
            .filter(|row| row.cleared_at.is_none())
            .map(|row| row.halt.kind)
            .collect()
    }

    const WINDOW: i64 = SpendLimits::STANDARD.gather_window.as_secs() as i64;

    /// A pod that could not be deleted stops every create and nothing else: the healthy pod beside it runs on, long
    /// past the gather window. Mutation: give `teardown` the hard stop of the automatic halts and both are deleted.
    #[test]
    fn a_teardown_halt_refuses_creates_and_never_deletes() {
        let rig = Rig::new();
        let guard = rig.guard(policy(), roomy());
        rig.create(&guard, "run-1").unwrap();
        rent_expired_warm(&rig, &guard, "exec-stuck");
        fail_the_expired_deletes(&rig);

        rig.clock.set(rig.clock.get() + 2 * HOUR);
        guard.tick().unwrap();

        assert_eq!(rig.mock.count(DELETE_POD_1), 0, "the healthy pod runs on");
        let error = rig.create(&guard, "run-2").unwrap_err();
        assert!(
            matches!(
                refusal(&error),
                SpendRefusal::Halted(halts) if halts.iter().any(|h| h.kind == HaltKind::Teardown)
            ),
            "{error:#}"
        );
    }

    /// A drain typed after a `teardown` halt is kept, and still deletes nothing. Mutation: keep only the first latch
    /// and the drain is lost.
    #[test]
    fn a_drain_after_a_teardown_halt_is_kept_and_deletes_nothing() {
        let rig = Rig::new();
        let guard = rig.guard(policy(), roomy());
        rig.create(&guard, "run-1").unwrap();
        rent_expired_warm(&rig, &guard, "exec-stuck");
        fail_the_expired_deletes(&rig);

        rig.db
            .latch_halt(HaltKind::Drain, "a human said so", rig.clock.get())
            .unwrap();
        rig.clock.set(rig.clock.get() + WINDOW + 60);
        guard.tick().unwrap();

        assert_eq!(
            latched_kinds(&rig.db),
            [HaltKind::Teardown, HaltKind::Drain]
        );
        assert_eq!(rig.mock.count(DELETE_POD_1), 0);
    }

    /// A `teardown` halt does not swallow a later hard stop: a burn latched an hour after it deletes the live pods
    /// once the burn's own gather window is over. Mutation: keep only the first latch and nothing is ever deleted.
    #[test]
    fn a_burn_after_a_teardown_halt_takes_effect_after_its_own_window() {
        let rig = Rig::new();
        let guard = rig.guard(policy(), roomy());
        rig.create(&guard, "run-1").unwrap();
        rent_expired_warm(&rig, &guard, "exec-stuck");
        fail_the_expired_deletes(&rig);

        rig.clock.set(rig.clock.get() + HOUR);
        rig.mock.state.lock().unwrap().spend_rate = 9.0;
        guard.tick().unwrap(); // latches Burn
        assert_eq!(rig.mock.count(DELETE_POD_1), 0, "still gathering");
        assert_eq!(rig.db.spend_halt().unwrap().unwrap().kind, HaltKind::Burn);

        rig.clock.set(rig.clock.get() + WINDOW);
        guard.tick().unwrap();
        assert_eq!(rig.mock.count(DELETE_POD_1), 1);
    }

    /// A delete that fails under a latched halt is still recorded, and the halt already in force keeps its effect.
    /// Mutation: keep only the first latch and the history holds the drain alone.
    #[test]
    fn a_failed_delete_under_a_latched_halt_is_recorded() {
        let rig = Rig::new();
        let guard = rig.guard(policy(), roomy());
        let stuck = rent_expired_warm(&rig, &guard, "exec-stuck");
        rig.db
            .latch_halt(HaltKind::Drain, "a human said so", rig.clock.get())
            .unwrap();

        fail_the_expired_deletes(&rig);

        assert_eq!(
            latched_kinds(&rig.db),
            [HaltKind::Drain, HaltKind::Teardown]
        );
        let recorded = rig.db.halt_history().unwrap().pop().unwrap().halt.reason;
        assert!(recorded.contains(&stuck), "{recorded}");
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

    /// After a drain the balance delta must match the ledger; a mismatch latches a halt.
    #[test]
    fn a_balance_delta_that_misses_the_ledger_latches_a_halt() {
        let rig = Rig::new();
        let guard = rig.guard(policy(), roomy());
        rig.create(&guard, "run-1").unwrap(); // reads balance 10.0 first
        rig.clock.set(rig.clock.get() + HOUR);
        rig.mock.state.lock().unwrap().balance = Some(9.78); // the 0.22 the pod accrued
        let (delta, ledger) = guard.settle(&rig).unwrap();
        assert!((delta - 0.22).abs() < 1e-9 && (ledger - 0.22).abs() < 1e-9);
        assert!(
            rig.db.spend_halt().unwrap().is_none(),
            "a matching delta latches nothing"
        );

        rig.mock.state.lock().unwrap().balance = Some(7.0); // 3 USD vanished
        guard.settle(&rig).unwrap();
        assert_eq!(
            rig.db.spend_halt().unwrap().unwrap().kind,
            HaltKind::Mismatch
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
        guard.delete_pod(&pod.id).unwrap();
        let (delta, ledger) = guard.settle(&rig).unwrap();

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
            guard.delete_pod(&pod.id).unwrap();
            let (delta, ledger) = guard.settle(&rig).unwrap();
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
    /// `GET /v2/billing/balance` must retry within the window instead of discarding `first_balance`, while an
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
        guard.delete_pod(&pod.id).unwrap();
        let (delta, ledger) = guard.settle(&rig).unwrap();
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
        guard.delete_pod(&pod.id).unwrap();
        let (delta, _) = guard.settle(&rig).unwrap();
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
            guard.delete_pod(&pod.id).unwrap();
            let err = guard.settle(&rig).unwrap_err();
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

    /// SC-006, the guard's half: a 5xx, a dropped connection and an unreadable 201 each prove nothing, so the
    /// intent stays open under the pod's name, and no second create of the class is sent. Mutation: count 500
    /// in `refused_for_certain` and the first case closes the intent and sends a second POST.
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
            let guard = rig.guard(policy(), roomy());
            {
                let mut state = rig.mock.state.lock().unwrap();
                match answer {
                    Some(answer) => state.next_creates.push_back(answer),
                    None => state.drop_create = true,
                }
            }
            let error = rig.create(&guard, "run-1").unwrap_err();
            assert!(
                matches!(hold(&error), CreateHold::Ambiguous { intent: 1, .. }),
                "{case}: {error:#}"
            );
            assert_eq!(rig.open_ids(), [1], "{case}");
            assert!(rig.db.spend_halt().unwrap().is_none(), "{case}");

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

    /// Each definite refusal closes its intent. 401, 402, 413 and 422 latch the halt no other candidate could
    /// escape; 400, 403 and 429 latch nothing. Mutation: drop a status from `refusal_halt` and its row is red.
    #[test]
    fn a_definite_refusal_closes_the_intent_and_latches_its_halt() {
        for (status, halt) in [
            (400, None),
            (401, Some(HaltKind::Key)),
            (402, Some(HaltKind::Payment)),
            (403, None),
            (413, Some(HaltKind::Contract)),
            (422, Some(HaltKind::Contract)),
            (429, None),
        ] {
            let rig = Rig::new();
            let guard = rig.guard(policy(), roomy());
            rig.mock.state.lock().unwrap().create = problem(status, "no");
            let error = rig.create(&guard, "run-1").unwrap_err();
            assert_eq!(
                error.downcast_ref::<CreateError>().map(|e| e.status),
                Some(status),
                "{error:#}"
            );
            assert!(rig.open_ids().is_empty(), "{status}");
            assert_eq!(
                rig.db.intent_outcome(1).unwrap(),
                IntentOutcome::Refused,
                "{status}"
            );
            assert_eq!(
                rig.db.spend_halt().unwrap().map(|h| h.kind),
                halt,
                "{status}"
            );
        }
    }

    /// An open intent's liability (its price over the maximum pod age) stays committed against the account's
    /// reserve for a create of another class, which is not blocked. It counts as spent in `settle`, capped at the
    /// maximum age. Mutations: drop the open intents from `committed`, or from `settle`'s ledger.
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

        rig.mock.state.lock().unwrap().list_fails = true;
        rig.clock.set(rig.clock.get() + 10 * HOUR);
        let (_, ledger) = guard.settle(&rig).unwrap();
        assert!((ledger - 0.66).abs() < 1e-9, "{ledger}");
    }

    /// No list before [`RESOLVE_AFTER_SECS`] judges an intent. At that age a listed pod of its name is
    /// adopted at Runpod's price, and the age delete then reaches it. Mutations: judge at any age and the early
    /// tick reads the list; adopt at the catalog price and the price assertion is red.
    #[test]
    fn a_late_list_that_shows_the_pod_adopts_it() {
        let rig = Rig::new();
        let guard = rig.guard(policy(), roomy());
        rig.mock.state.lock().unwrap().drop_create = true;
        rig.create(&guard, "run-1").unwrap_err();
        rig.mock.state.lock().unwrap().pods = pod_page(&[("pod-9".to_string(), rig.name(1))]);

        rig.at(RESOLVE_AFTER_SECS - 1);
        guard.tick().unwrap();
        assert_eq!(rig.mock.count(LIST), 0, "too early to look");
        assert_eq!(rig.open_ids(), [1]);

        rig.at(RESOLVE_AFTER_SECS);
        assert_eq!(
            guard.intent_outcome(1).unwrap(),
            IntentOutcome::Created {
                pod_id: "pod-9".into(),
                price_per_hr: 0.25
            }
        );
        assert_eq!(rig.live_pod_ids(), ["pod-9"]);

        rig.at(3 * HOUR);
        guard.tick().unwrap();
        assert_eq!(
            rig.mock.count("DELETE /v2/pods/pod-9"),
            1,
            "adopted, then aged out from the time of its create"
        );
    }

    /// An intent is `absent` only after two successful lists [`MISS_SPACING_SECS`] apart that do not show its
    /// pod. A failed list says nothing, however old the intent is. Mutations: close on the first miss; drop the
    /// spacing; read a failed list as an empty one. Each closes the intent too early.
    #[test]
    fn an_intent_is_absent_only_after_two_spaced_lists_without_it() {
        let rig = Rig::new();
        let guard = rig.guard(policy(), roomy());
        rig.mock.state.lock().unwrap().drop_create = true;
        rig.create(&guard, "run-1").unwrap_err();

        rig.mock.state.lock().unwrap().list_fails = true;
        for secs in [RESOLVE_AFTER_SECS, RESOLVE_AFTER_SECS + HOUR] {
            rig.at(secs);
            assert_eq!(guard.intent_outcome(1).unwrap(), IntentOutcome::Open);
        }
        rig.mock.state.lock().unwrap().list_fails = false;

        let first = RESOLVE_AFTER_SECS + 2 * HOUR;
        for secs in [first, first + MISS_SPACING_SECS - 1] {
            rig.at(secs);
            assert_eq!(
                guard.intent_outcome(1).unwrap(),
                IntentOutcome::Open,
                "one miss, or two closer than the spacing"
            );
        }
        rig.at(first + MISS_SPACING_SECS);
        assert_eq!(guard.intent_outcome(1).unwrap(), IntentOutcome::Absent);
        assert!(rig.live_pod_ids().is_empty());
        rig.mock.state.lock().unwrap().drop_create = false;
        rig.create(&guard, "run-1")
            .expect("the class is free again");
    }

    /// A list is dated when it is requested. The tick reads the account's limits first, and a slow answer there
    /// must not date the list back: two lists made a second apart would count as two spaced observations and
    /// close the intent early. Mutation: pass the time the tick began as the list's time.
    #[test]
    fn a_list_is_dated_when_it_is_requested_not_when_the_tick_began() {
        let rig = Rig::new();
        let slow = Arc::new(AtomicI64::new(0));
        let (clock, delay) = (rig.clock.clone(), Arc::clone(&slow));
        let guard = SpendGuard::new(
            RunPod::with_base("key".into(), rig.mock.base.clone()).unwrap(),
            &rig.db,
            policy(),
            roomy(),
            move || clock.get() + delay.load(Ordering::SeqCst),
        );
        rig.mock.state.lock().unwrap().drop_create = true;
        rig.create(&guard, "run-1").unwrap_err();

        // The tick begins when the intent falls due, and its limits read takes 100 s.
        let taken = Arc::clone(&slow);
        rig.mock.state.lock().unwrap().on_limits =
            Some(Box::new(move || taken.store(100, Ordering::SeqCst)));
        rig.at(RESOLVE_AFTER_SECS);
        guard.tick().unwrap();

        // Another observer lists one second after that list.
        rig.at(RESOLVE_AFTER_SECS + 1);
        assert_eq!(guard.intent_outcome(1).unwrap(), IntentOutcome::Open);
        assert_eq!(rig.mock.count(LIST), 2);
    }

    /// An absent create counts against the breakers: a run whose creates keep going unanswered stops. Mutation:
    /// count only `open` and `created` intents and the second create is sent.
    #[test]
    fn an_absent_create_still_counts_against_the_breaker() {
        let rig = Rig::new();
        let guard = rig.guard(
            policy(),
            SpendLimits {
                max_creates_per_plan: 1,
                ..roomy()
            },
        );
        rig.mock.state.lock().unwrap().drop_create = true;
        rig.create(&guard, "run-1").unwrap_err();
        for secs in [RESOLVE_AFTER_SECS, RESOLVE_AFTER_SECS + MISS_SPACING_SECS] {
            rig.at(secs);
            guard.tick().unwrap();
        }
        assert!(rig.open_ids().is_empty());
        let error = rig.create(&guard, "run-1").unwrap_err();
        assert!(
            matches!(refusal(&error), SpendRefusal::Breaker(_)),
            "{error:#}"
        );
        assert_eq!(rig.mock.count(POST), 1);
    }

    /// Every create is sent under the name of its own intent, and a name is never handed out again, not even
    /// after the pod is gone. Mutation: name the pod by the run id and the two names are equal.
    #[test]
    fn every_create_is_sent_under_its_own_intent_name() {
        let rig = Rig::new();
        let guard = rig.guard(policy(), roomy());
        rig.mock.state.lock().unwrap().rented = Some(Vec::new());
        let first = rig.create(&guard, "run-1").unwrap();
        guard.delete_pod(&first.id).unwrap();
        rig.create(&guard, "run-1").unwrap();
        assert_eq!(rig.mock.rented()[0].1, rig.name(2));
        assert_eq!(first.name, rig.name(1));
        assert!(rig.open_ids().is_empty());
    }

    /// A guard whose database changed schema under it (a `state reset` while it ran) sends nothing. Mutation:
    /// drop the check in `reserve` and the create is sent.
    #[test]
    fn a_guard_under_a_changed_schema_creates_nothing() {
        let rig = Rig::new();
        let guard = rig.guard(policy(), roomy());
        rig.db.stamp_schema(99);
        let error = rig.create(&guard, "run-1").unwrap_err();
        assert!(
            matches!(refusal(&error), SpendRefusal::SchemaChanged),
            "{error:#}"
        );
        assert_eq!(rig.mock.count(POST), 0);
    }

    /// A 201 whose pod cannot be recorded is held like an unanswered create: the intent stays open under the
    /// pod's name, and the caller waits for the list instead of trying again. Mutation: return the database
    /// error as it is and the provision loop would count it as a capacity miss.
    #[test]
    fn a_created_pod_that_cannot_be_recorded_is_ambiguous() {
        let rig = Rig::new();
        let guard = rig.guard(policy(), roomy());
        rig.db.refuse_ledger_inserts();
        let error = rig.create(&guard, "run-1").unwrap_err();
        assert!(
            matches!(hold(&error), CreateHold::Ambiguous { intent: 1, .. }),
            "{error:#}"
        );
        assert_eq!(rig.open_ids(), [1]);
    }

    /// Two guards on one state database: the checks and the intent insert are one atomic step, so exactly one of
    /// two simultaneous creates passes a creates-per-hour breaker of one, in every round.
    #[test]
    fn two_guards_on_one_database_cannot_both_pass_a_breaker() {
        let mock = Mock::start();
        mock.state.lock().unwrap().balance = Some(100.0);
        let limits = SpendLimits {
            max_creates_per_hour: 1,
            ..roomy()
        };
        let wide = SpendPolicy {
            budget_usd: 100.0,
            ..policy()
        };
        for round in 0..10 {
            let path = std::env::temp_dir()
                .join(format!("poot-spend-race-{}-{round}.db", std::process::id()));
            let _ = std::fs::remove_file(&path);
            let path = path.to_string_lossy().into_owned();
            // Create the schema and mint the state id first: the race is about creates, not about opening.
            Db::open(&path).unwrap().pod_owner_prefix().unwrap();
            let gate = std::sync::Barrier::new(2);
            let outcomes: Vec<bool> = std::thread::scope(|scope| {
                let workers: Vec<_> = ["run-a", "run-b"]
                    .into_iter()
                    .map(|run| {
                        let (path, gate, base) = (&path, &gate, mock.base.clone());
                        scope.spawn(move || {
                            let db = Db::open(path).unwrap();
                            let guard = SpendGuard::new(
                                RunPod::with_base("key".into(), base).unwrap(),
                                &db,
                                wide,
                                limits,
                                || 1_000_000,
                            );
                            let owner = db.pod_owner_prefix().unwrap();
                            let env = HashMap::new();
                            gate.wait();
                            guard
                                .create_pod(&CreateSpec {
                                    owner: &owner,
                                    run_id: run,
                                    // Two classes, so only the breaker's atomicity can stop the second.
                                    class: run,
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
                                .is_ok()
                        })
                    })
                    .collect();
                workers.into_iter().map(|w| w.join().unwrap()).collect()
            });
            assert_eq!(
                outcomes.iter().filter(|ok| **ok).count(),
                1,
                "round {round}: {outcomes:?}"
            );
        }
    }

    /// A plan that may hold a pod for `hours`, with budget room for it.
    fn holding(hours: u64) -> SpendPolicy {
        SpendPolicy {
            budget_usd: 100.0,
            max_pod_age: Duration::from_secs(hours * 3600),
            ..policy()
        }
    }

    /// POOT-1717 (acceptance): a pod's limit is its own, recorded by the create that rented it. The ticker of a
    /// plan that holds pods for 1 h runs beside a pod a 12 h plan rented and leaves it past that hour; the same
    /// ticker deletes it once the pod's own 12 h are over. Mutation: judge a pod by the ticking plan's
    /// `max_pod_age` and the first assertion is red.
    #[test]
    fn a_ticker_with_a_short_maximum_age_leaves_a_longer_pod_until_its_own_limit() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicI64, Ordering};

        let mock = Mock::start();
        let path =
            std::env::temp_dir().join(format!("poot-spend-limits-{}.db", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let path = path.to_string_lossy().into_owned();
        let db = Db::open(&path).unwrap();
        let sweep = SpendGuard::new(
            RunPod::with_base("key".into(), mock.base.clone()).unwrap(),
            &db,
            holding(12),
            roomy(),
            || 1_000_000,
        );
        create_for(&db, &sweep, "run-sweep", CLASS).unwrap();

        let clock = Arc::new(AtomicI64::new(1_000_000 + 2 * HOUR));
        let ticker_clock = Arc::clone(&clock);
        let ticker = Ticker::start(
            path,
            RunPod::with_base("key".into(), mock.base.clone()).unwrap(),
            holding(1),
            roomy(),
            Arc::new(Mutex::new(PlanScope::default())),
            Duration::from_millis(10),
            move || ticker_clock.load(Ordering::SeqCst),
        );
        // Three more reads of the account's limits: two whole ticks ran since the call.
        let ticked = || {
            let from = mock.count("GET /v2/account/limits");
            for _ in 0..1000 {
                if mock.count("GET /v2/account/limits") >= from + 3 {
                    return;
                }
                #[expect(
                    clippy::disallowed_methods,
                    reason = "legacy background ticker test polls real thread"
                )]
                std::thread::sleep(Duration::from_millis(10));
            }
            panic!("the ticker stopped ticking");
        };
        ticked();
        assert_eq!(mock.count(DELETE_POD_1), 0, "two hours into its twelve");

        clock.store(1_000_000 + 12 * HOUR - 1, Ordering::SeqCst);
        ticked();
        assert_eq!(mock.count(DELETE_POD_1), 0, "a second short of its limit");

        clock.store(1_000_000 + 12 * HOUR, Ordering::SeqCst);
        ticked();
        assert_eq!(mock.count(DELETE_POD_1), 1, "past its own limit");
        drop(ticker);
        assert!(db.spend_live_pods().unwrap().is_empty());
    }

    /// The other way round: a pod a 1 h plan rented is deleted at its own limit by the tick of a plan that holds
    /// pods for 12 h. Mutation: judge a pod by the ticking plan's `max_pod_age` and it lives eleven hours too long.
    #[test]
    fn a_pod_past_its_own_limit_is_deleted_by_a_longer_plans_tick() {
        let rig = Rig::new();
        let short = rig.guard(holding(1), roomy());
        rig.create(&short, "run-short").unwrap();
        let long = rig.guard(holding(12), roomy());
        rig.at(HOUR - 1);
        long.tick().unwrap();
        assert_eq!(rig.mock.count(DELETE_POD_1), 0);
        rig.at(HOUR);
        long.tick().unwrap();
        assert_eq!(rig.mock.count(DELETE_POD_1), 1);
    }

    /// The reserve counts what each live pod may still bill up to that pod's own limit: a 1 h plan cannot rent
    /// into the money a 12 h pod is still owed (0.22 per hour, 2.64 USD). Mutation: count live pods up to the
    /// creating plan's `max_pod_age` and the create goes through.
    #[test]
    fn the_reserve_counts_each_live_pod_up_to_its_own_limit() {
        let rig = Rig::new();
        let long = rig.guard(holding(12), roomy());
        create_for(&rig.db, &long, "run-long", "long").unwrap();
        rig.mock.state.lock().unwrap().balance = Some(3.0);
        let short = rig.guard(holding(1), roomy());

        let error = create_for(&rig.db, &short, "run-short", "short").unwrap_err();

        let SpendRefusal::BelowReserve { committed, .. } = refusal(&error) else {
            panic!("{error:#}");
        };
        assert!((committed - (2.64 + 0.22)).abs() < 1e-9, "{committed}");
        assert_eq!(rig.mock.count(POST), 1);
    }

    /// `settle` charges another plan's unresolved create up to that create's own limit: two hours in, a 12 h
    /// create has billed two hours also in the eyes of a 1 h plan. Mutation: cap it at the settling plan's
    /// `max_pod_age` and the ledger comes out one hour short.
    #[test]
    fn an_unresolved_create_of_another_plan_is_charged_up_to_its_own_limit() {
        let rig = Rig::new();
        let short = rig.guard(holding(1), roomy());
        let long = rig.guard(holding(12), roomy());
        rig.mock.state.lock().unwrap().drop_create = true;
        create_for(&rig.db, &long, "run-long", "long").unwrap_err();
        rig.mock.state.lock().unwrap().drop_create = false;
        create_for(&rig.db, &short, "run-short", "short").unwrap();

        rig.at(2 * HOUR);
        rig.mock.state.lock().unwrap().balance = Some(10.0 - 2.0 * (0.22 + 0.22));
        let (_, ledger) = short.settle(&rig).unwrap();

        assert!((ledger - 2.0 * (0.22 + 0.22)).abs() < 1e-9, "{ledger}");
    }

    /// A tick that runs while a claim is moving a pod's limit waits for it: it never deletes the pod by the limit
    /// the claim is replacing. Mutation: read the live pods of `pods_to_delete` outside the write lock.
    #[test]
    fn a_tick_waits_for_the_claim_that_is_moving_a_limit() {
        let mock = Mock::start();
        let path = std::env::temp_dir().join(format!("poot-spend-claim-{}.db", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let path = path.to_string_lossy().into_owned();
        let db = Db::open(&path).unwrap();
        let client = || RunPod::with_base("key".into(), mock.base.clone()).unwrap();
        let renter = SpendGuard::new(client(), &db, holding(1), roomy(), || 1_000_000);
        create_for(&db, &renter, "run-1", CLASS).unwrap();
        let limits_before_tick = mock.count("GET /v2/account/limits");

        let mut ticking = None;
        db.spend_atomically(|| {
            db.spend_claim_pod("pod-1", "run-2", 1_000_000, 1_000_000 + 12 * HOUR)?;
            let (path, rp) = (path.clone(), client());
            ticking = Some(std::thread::spawn(move || {
                let db = Db::open(&path).unwrap();
                SpendGuard::new(rp, &db, holding(1), roomy(), || 1_000_000 + 2 * HOUR).tick()
            }));
            // Long enough for a tick that does not wait to have read the old limit and sent its delete.
            #[expect(
                clippy::disallowed_methods,
                reason = "legacy background ticker test waits on real thread"
            )]
            std::thread::sleep(Duration::from_millis(500));
            assert_eq!(mock.count(DELETE_POD_1), 0, "deleted under the claim");
            Ok(())
        })
        .unwrap();
        ticking.unwrap().join().unwrap().unwrap();

        assert_eq!(mock.count(DELETE_POD_1), 0);
        assert_eq!(
            mock.count("GET /v2/account/limits"),
            limits_before_tick + 1,
            "the tick ran"
        );
    }

    /// A pod of no GPU would be priced at nothing, so it could not be budgeted: it is refused before a create is
    /// recorded or sent. Mutation: judge the catalog's per-GPU price instead of the pod's.
    #[test]
    fn a_gpu_count_of_zero_rents_nothing() {
        let rig = Rig::new();
        let guard = rig.guard(policy(), roomy());
        let owner = rig.db.pod_owner_prefix().unwrap();
        let env = HashMap::new();

        let error = guard
            .create_pod(&CreateSpec {
                owner: &owner,
                run_id: "run-1",
                class: CLASS,
                image: "img",
                gpu_type_id: "NVIDIA GeForce RTX 3090",
                cloud_type: CloudType::Community,
                gpu_count: 0,
                container_disk_gb: 10,
                ports: &["22/tcp"],
                env: &env,
                network_volume_id: None,
                data_center_ids: &[],
                min_cuda_version: None,
            })
            .unwrap_err();

        assert!(
            matches!(refusal(&error), SpendRefusal::NoCatalogPrice { .. }),
            "{error:#}"
        );
        assert_eq!(rig.mock.count(POST), 0);
        assert!(rig.open_ids().is_empty());
    }

    /// A ledger row whose create recorded its create instant as its limit (and zero price) stops nothing else: a
    /// tick deletes it and leaves the others to their own limits, and the list pass and `halt --now` still act.
    #[test]
    fn a_create_that_recorded_no_rate_blocks_nothing() {
        let rig = Rig::new();
        let guard = rig.guard(policy(), roomy());
        rig.create(&guard, "run-1").unwrap();
        let intent = rig
            .db
            .insert_intent(
                &NewIntent {
                    plan_id: "run-zero",
                    class: "zero",
                    gpu: "NVIDIA GeForce RTX 3090",
                    cloud: "COMMUNITY",
                    rate: 0.0,
                    expires_at: rig.clock.get(),
                },
                rig.clock.get(),
            )
            .unwrap();
        rig.db
            .intent_created(intent, "pod-zero", 0.0, rig.clock.get())
            .unwrap();

        rig.at(60);
        guard.tick().unwrap();
        assert_eq!(rig.mock.count("DELETE /v2/pods/pod-zero"), 1);
        assert_eq!(rig.mock.count(DELETE_POD_1), 0, "inside its own limit");
        assert_eq!(rig.live_pod_ids(), ["pod-1"]);

        assert_eq!(halt_now(&rig.db, &guard, &SystemClock::start()).unwrap(), 1);
        assert_eq!(rig.mock.count(DELETE_POD_1), 1);
        record_gone_pods(&rig.db, &guard).unwrap();
    }

    /// The ticker runs `tick` on its own thread while the caller is blocked: a pod that passes its maximum age
    /// (by the injected clock) is deleted without the caller ever calling `tick`, and not before.
    #[test]
    fn the_ticker_ticks_while_the_main_thread_is_blocked() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicI64, Ordering};

        let mock = Mock::start();
        let path =
            std::env::temp_dir().join(format!("poot-spend-ticker-{}.db", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let path = path.to_string_lossy().into_owned();
        let clock = Arc::new(AtomicI64::new(1_000_000));
        let db = Db::open(&path).unwrap();
        let main_clock = Arc::clone(&clock);
        let guard = SpendGuard::new(
            RunPod::with_base("key".into(), mock.base.clone()).unwrap(),
            &db,
            policy(),
            roomy(),
            move || main_clock.load(Ordering::SeqCst),
        );
        let owner = db.pod_owner_prefix().unwrap();
        let env = HashMap::new();
        guard
            .create_pod(&CreateSpec {
                owner: &owner,
                run_id: "run-1",
                class: CLASS,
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
            .unwrap();

        let limits_before_ticker = mock.count("GET /v2/account/limits");
        let ticker_clock = Arc::clone(&clock);
        let ticker = Ticker::start(
            path,
            RunPod::with_base("key".into(), mock.base.clone()).unwrap(),
            policy(),
            roomy(),
            guard.shared_plan(),
            Duration::from_millis(10),
            move || ticker_clock.load(Ordering::SeqCst),
        );
        let wait_for = |request: &str, min_count: usize| {
            for _ in 0..500 {
                if mock.count(request) >= min_count {
                    return;
                }
                #[expect(
                    clippy::disallowed_methods,
                    reason = "legacy background ticker test polls real thread"
                )]
                std::thread::sleep(Duration::from_millis(10));
            }
        };
        wait_for("GET /v2/account/limits", limits_before_ticker + 1);
        assert!(
            mock.count("GET /v2/account/limits") > limits_before_ticker,
            "the ticker has ticked"
        );
        assert_eq!(mock.count(DELETE_POD_1), 0, "the pod is not old yet");

        clock.fetch_add(3 * HOUR, Ordering::SeqCst);
        wait_for(DELETE_POD_1, 1);
        assert_eq!(
            mock.count(DELETE_POD_1),
            1,
            "the ticker deleted the aged pod"
        );
        drop(ticker);
        assert!(db.spend_live_pods().unwrap().is_empty());
    }

    /// POOT-1719 (acceptance a, b): two concurrent plans each within their own burn limits (exec with
    /// `--max-price-per-hour 0.4` -> limit `0.9` on a `0.3` pod beside a sweep with limit `1.2` on a `0.7` pod,
    /// `spendRate.current = 1.0`) do not latch a burn halt or delete the sweep's pod after the gather window;
    /// rogue outside spend (`1.7 > 1.6`), a crashed sibling exceeding its own limit (`2.0 > 1.2`, `current = 2.3 > 2.1`),
    /// and a holder absent from `plan_limits` (zero credit, fail-closed) each latch a burn halt.
    #[test]
    fn concurrent_plans_within_their_own_burn_limits_do_not_latch_while_runaways_do() {
        let rig = Rig::new();
        rig.mock.state.lock().unwrap().balance = Some(100.0);

        let sweep_policy = SpendPolicy {
            budget_usd: 40.0,
            max_burn_usd_per_hour: 1.2,
            max_pod_age: Duration::from_secs(3 * HOUR as u64),
        };
        let exec_policy = SpendPolicy {
            budget_usd: 5.0,
            max_burn_usd_per_hour: 0.9,
            max_pod_age: Duration::from_secs(HOUR as u64),
        };
        let sweep = rig.guard(sweep_policy, roomy());
        let exec = rig.guard(exec_policy, roomy());

        rig.mock.state.lock().unwrap().gpu_price = 0.7;
        let sweep_pod = create_for(&rig.db, &sweep, "run-sweep", "sweep-class").unwrap();
        assert_eq!(sweep_pod.id, "pod-1");

        rig.mock.state.lock().unwrap().spend_rate = 0.7;
        rig.mock.state.lock().unwrap().gpu_price = 0.3;
        let exec_pod = create_for(&rig.db, &exec, "exec-small", "exec-class").unwrap();
        assert_eq!(exec_pod.id, "pod-2");

        // Total account spend is 0.7 + 0.3 = 1.0: above exec's standalone 0.9, inside effective 0.9 + min(0.7, 1.2) = 1.6.
        rig.mock.state.lock().unwrap().spend_rate = 1.0;
        exec.tick().unwrap();
        sweep.tick().unwrap();
        assert!(
            rig.db.spend_halt().unwrap().is_none(),
            "concurrent plans within their own limits must not latch: {:?}",
            rig.db.spend_halt().unwrap()
        );

        // Thirty minutes later (past the gather window), neither pod is deleted.
        rig.at(WINDOW + 60);
        exec.tick().unwrap();
        assert_eq!(
            rig.mock.count(DELETE_POD_1),
            0,
            "the sweep's pod must not be deleted"
        );
        assert_eq!(rig.mock.count("DELETE /v2/pods/pod-2"), 0);

        // Rogue outside pod adds 0.7 USD/h -> current = 1.7 > 1.6 (even though 0.9 + 1.2 = 2.1) -> exec's tick latches Burn.
        rig.mock.state.lock().unwrap().spend_rate = 1.7;
        exec.tick().unwrap();
        let halt = rig
            .db
            .spend_halt()
            .unwrap()
            .expect("rogue outside spend past effective burn limit must latch Burn");
        assert_eq!(halt.kind, HaltKind::Burn);
        assert!(halt.reason.contains("1.60"), "{}", halt.reason);

        // Crashed sibling exceeding its own max_burn (db_live_rate(B) = 2.0 > 1.2): credit caps at 1.2, so exec catches 2.3 > 2.1.
        rig.db
            .clear_halt_by_id(1, "rogue pod reviewed", rig.clock.get())
            .unwrap();
        let extra = rig
            .db
            .insert_intent(
                &NewIntent {
                    plan_id: "run-sweep",
                    class: "sweep-extra",
                    gpu: "NVIDIA GeForce RTX 3090",
                    cloud: "COMMUNITY",
                    rate: 1.3,
                    expires_at: rig.clock.get() + 3 * HOUR,
                },
                rig.clock.get(),
            )
            .unwrap();
        rig.db
            .intent_created(extra, "pod-sweep-extra", 1.3, rig.clock.get())
            .unwrap();
        rig.mock.state.lock().unwrap().spend_rate = 2.1;
        exec.tick().unwrap();
        assert!(
            rig.db.spend_halt().unwrap().is_none(),
            "at capped credit 0.9 + 1.2 = 2.1: {:?}",
            rig.db.spend_halt().unwrap()
        );
        rig.mock.state.lock().unwrap().spend_rate = 2.3;
        exec.tick().unwrap();
        assert_eq!(
            rig.db.spend_halt().unwrap().map(|h| h.kind),
            Some(HaltKind::Burn),
            "crashed sibling over its own max_burn gets credit capped at max_burn(B) = 1.2"
        );

        // Unknown holder (no row in `plan_limits`) receives zero credit (fail-closed).
        let rig = Rig::new();
        rig.mock.state.lock().unwrap().balance = Some(100.0);
        let unknown = rig
            .db
            .insert_intent(
                &NewIntent {
                    plan_id: "run-unrecorded",
                    class: "unrecorded-class",
                    gpu: "NVIDIA GeForce RTX 3090",
                    cloud: "COMMUNITY",
                    rate: 0.7,
                    expires_at: rig.clock.get() + HOUR,
                },
                rig.clock.get(),
            )
            .unwrap();
        rig.db
            .intent_created(unknown, "pod-unrecorded", 0.7, rig.clock.get())
            .unwrap();
        rig.mock.state.lock().unwrap().gpu_price = 0.3;
        let exec = rig.guard(exec_policy, roomy());
        create_for(&rig.db, &exec, "exec-small", "exec-class").unwrap();
        rig.mock.state.lock().unwrap().spend_rate = 1.0;
        exec.tick().unwrap();
        assert_eq!(
            rig.db.spend_halt().unwrap().map(|h| h.kind),
            Some(HaltKind::Burn),
            "holder without plan_limits entry must receive zero credit"
        );
    }

    /// POOT-1719 (acceptance c, plus account spend-rate ceiling): a plan whose candidate create would push its
    /// own live rate past its own `max_burn_usd_per_hour` is refused with `OverBurnLimit` before POSTing (without
    /// latching an account-wide halt), a plan whose live pod reports a higher price than its `max_burn` latches
    /// `Burn` on tick even before `spendRate.current` updates, and a create that would push `spendRate.current`
    /// past a positive `spendRate.limit` is refused with `OverAccountSpendLimit`.
    #[test]
    fn a_plan_exceeding_its_own_burn_limit_is_refused_on_create() {
        let rig = Rig::new();
        rig.mock.state.lock().unwrap().balance = Some(100.0);
        rig.mock.state.lock().unwrap().gpu_price = 0.7;
        let guard = rig.guard(
            SpendPolicy {
                budget_usd: 20.0,
                max_burn_usd_per_hour: 0.5,
                max_pod_age: Duration::from_secs(HOUR as u64),
            },
            roomy(),
        );

        let err = rig
            .create(&guard, "exec-too-expensive")
            .expect_err("0.7 USD/h pod must be refused under 0.5 USD/h max_burn");
        assert!(
            matches!(
                refusal(&err),
                SpendRefusal::OverBurnLimit { limit, live, pod }
                    if (*limit - 0.5).abs() < 1e-9 && live.abs() < 1e-9 && (*pod - 0.7).abs() < 1e-9
            ),
            "{err:#}"
        );
        assert_eq!(rig.mock.count(POST), 0, "{err:#}");
        assert!(
            rig.db.spend_halt().unwrap().is_none(),
            "refusing an over-cap create must not latch a global halt"
        );

        // Catalog says 0.40 <= 0.50, but the 201 answer reports cost 0.60 > 0.50: next tick latches Burn from
        // `db_live_rate(self)` even while `spendRate.current` is still 0.0.
        rig.mock.state.lock().unwrap().gpu_price = 0.4;
        rig.mock.state.lock().unwrap().next_creates.push_back((
            201,
            r#"{"id":"pod-dearer","name":"n","status":"PROVISIONING","cost":0.6}"#.to_string(),
        ));
        let pod = rig.create(&guard, "exec-reported-dearer").unwrap();
        assert_eq!(pod.id, "pod-dearer");
        assert_eq!(rig.mock.state.lock().unwrap().spend_rate, 0.0);
        guard.tick().unwrap();
        assert_eq!(
            rig.db.spend_halt().unwrap().map(|h| h.kind),
            Some(HaltKind::Burn),
            "db_live_rate(self) > max_burn(self) must latch Burn on tick"
        );

        // Account ceiling (`spendRate.current + new_rate <= spendRate.limit` when `limit > 0`).
        let rig = Rig::new();
        {
            let mut state = rig.mock.state.lock().unwrap();
            state.balance = Some(500.0);
            state.gpu_price = 0.3;
            state.spend_rate = 79.8;
            state.spend_rate_limit = 80.0;
        }
        let ceiling_guard = rig.guard(
            SpendPolicy {
                budget_usd: 50.0,
                max_burn_usd_per_hour: 85.0,
                max_pod_age: Duration::from_secs(HOUR as u64),
            },
            roomy(),
        );
        let err = rig
            .create(&ceiling_guard, "exec-over-ceiling")
            .expect_err("79.8 + 0.3 > 80.0 account limit must refuse");
        assert!(
            matches!(
                refusal(&err),
                SpendRefusal::OverAccountSpendLimit { limit, current, pod }
                    if (*limit - 80.0).abs() < 1e-9 && (*current - 79.8).abs() < 1e-9 && (*pod - 0.3).abs() < 1e-9
            ),
            "{err:#}"
        );
        assert_eq!(rig.mock.count(POST), 0);

        // `spendRate.limit == 0` disables the account-ceiling check.
        rig.mock.state.lock().unwrap().spend_rate_limit = 0.0;
        rig.create(&ceiling_guard, "exec-no-ceiling").unwrap();
        assert_eq!(rig.mock.count(POST), 1);
    }

    /// POOT-1719 (F2, F3): a replacement `create_pod` after a failed pod delete (`deleted_at IS NULL`, even after
    /// `clear_run_pod`) still counts the live first pod in `own_live + price` and refuses `OverBurnLimit`, whereas a
    /// confirmed pod delete (`deleted_at IS NOT NULL`) drops `own_live` to `0.0` and admits the replacement; and
    /// rolled-back creates or claims never mutate `SharedPlan`.
    #[test]
    fn replacement_create_counts_unconfirmed_delete_and_rollbacks_keep_shared_plan() {
        let rig = Rig::new();
        {
            let mut state = rig.mock.state.lock().unwrap();
            state.balance = Some(100.0);
            state.gpu_price = 0.7;
        }
        let guard = rig.guard(
            SpendPolicy {
                budget_usd: 20.0,
                max_burn_usd_per_hour: 1.2,
                max_pod_age: Duration::from_secs(HOUR as u64),
            },
            roomy(),
        );
        rig.db
            .create_run(&Run {
                id: "run-1".into(),
                kind: "sweep".into(),
                git_ref: "HEAD=abc".into(),
                scenario: "decode".into(),
                models: vec!["m".into()],
                gpu_types: CLASS.into(),
                image: "ghcr.io/kikijiki/poot-bench:latest".into(),
                status: "sweeping".into(),
                pod_id: None,
                repeats: 1,
            })
            .unwrap();

        let first = rig.create(&guard, "run-1").unwrap();
        assert_eq!(first.id, "pod-1");
        assert_eq!(
            *guard.shared_plan().lock().unwrap(),
            PlanScope::Bound("run-1".to_string())
        );
        rig.db
            .set_pod("run-1", "pod-1", Some("1.2.3.4"), Some(40001))
            .unwrap();

        // Failed DELETE (`500`) leaves `ledger.deleted_at IS NULL` even after `clear_run_pod` clears `runs.pod_id`.
        rig.mock.state.lock().unwrap().fail_deletes = 1;
        guard.delete_pod("pod-1").expect_err("500 DELETE must fail");
        rig.db.clear_run_pod("run-1").unwrap();
        assert!(rig.db.spend_live_pod("pod-1").unwrap().is_some());

        let err = rig
            .create(&guard, "run-1")
            .expect_err("0.70 + 0.70 > 1.20 must refuse while pod-1 delete is unconfirmed");
        assert!(
            matches!(
                refusal(&err),
                SpendRefusal::OverBurnLimit { limit, live, pod }
                    if (*limit - 1.2).abs() < 1e-9
                        && (*live - 0.7).abs() < 1e-9
                        && (*pod - 0.7).abs() < 1e-9
            ),
            "{err:#}"
        );
        assert_eq!(rig.mock.count(POST), 1);
        assert!(rig.db.spend_halt().unwrap().is_none());

        // Confirmed DELETE sets `ledger.deleted_at`, dropping `own_live` to 0.0 and admitting the replacement.
        guard.delete_pod("pod-1").unwrap();
        assert!(rig.db.spend_live_pod("pod-1").unwrap().is_none());
        let second = rig.create(&guard, "run-1").unwrap();
        assert_eq!(second.id, "pod-2");
        assert_eq!(rig.mock.count(POST), 2);

        // F3: rolled-back `create_pod` and rolled-back `claim_pod` (after `admit_claim` ran) keep `SharedPlan` intact.
        let other_guard = rig.guard(
            SpendPolicy {
                budget_usd: 20.0,
                max_burn_usd_per_hour: 1.2,
                max_pod_age: Duration::from_secs(HOUR as u64),
            },
            roomy(),
        );
        assert_eq!(
            *other_guard.shared_plan().lock().unwrap(),
            PlanScope::Candidates(Vec::new())
        );
        other_guard.seed_candidates(vec!["candidate-1".into()]);
        rig.mock.state.lock().unwrap().gpu_price = 1.5;
        rig.create(&other_guard, "run-rolled-back")
            .expect_err("1.5 > 1.2 refuses inside reserve");
        assert_eq!(
            *other_guard.shared_plan().lock().unwrap(),
            PlanScope::Candidates(vec!["candidate-1".to_string()]),
            "refused create must not overwrite SharedPlan"
        );

        // Create `run-claimant` owned by one owner, then call `claim_pod` with a stale `recorded` owner so
        // `admit_claim` succeeds inside the tx before `Db::claim_pod` rolls back with `ClaimRefused::Changed`.
        rig.db.set_status("run-1", "done").unwrap();
        let actual_owner = crate::db::ExecOwner::current().unwrap();
        let mut stale_owner = actual_owner.clone();
        stale_owner.start_ticks = format!("{}-stale", actual_owner.start_ticks);
        rig.db
            .create_run_with_owner(
                &Run {
                    id: "run-claimant".into(),
                    kind: "exec".into(),
                    git_ref: String::new(),
                    scenario: "exec".into(),
                    models: Vec::new(),
                    gpu_types: CLASS.into(),
                    image: "ghcr.io/kikijiki/poot-bench:latest".into(),
                    status: "provisioning".into(),
                    pod_id: None,
                    repeats: 1,
                },
                Some(&actual_owner),
            )
            .unwrap();
        let claim = PodClaim {
            run_id: "run-claimant",
            recorded: &stale_owner,
            owner: &actual_owner,
            pod_id: "pod-2",
            endpoint: Some(("1.2.3.4", 40001)),
        };
        let claim_res = rig
            .db
            .claim_pod(&claim, other_guard.claim_admission())
            .unwrap();
        assert_eq!(claim_res, Err(ClaimRefused::Changed));
        assert_eq!(
            *other_guard.shared_plan().lock().unwrap(),
            PlanScope::Candidates(vec!["candidate-1".to_string()]),
            "rolled-back claim_pod must not mutate SharedPlan before commit"
        );
    }

    /// POOT-1683 (item 3): each invocation of a spending command inserts exactly one row in `budgets`
    /// (`plan_id`, `budget_usd`, `max_burn`, `created_at`): multiple creates in one invocation do not add extra
    /// rows, a refused resume or create before bind adds zero rows, an admitted resume invocation adds one new
    /// row, and `check_budget` enforces the persisted `budgets` row.
    #[test]
    fn each_invocation_records_one_budgets_row_and_enforces_it_from_sqlite() {
        let rig = Rig::new();
        rig.mock.state.lock().unwrap().balance = Some(100.0);

        // A refused create before binding writes 0 rows to `budgets`.
        let tiny = rig.guard(
            SpendPolicy {
                budget_usd: 0.10,
                max_burn_usd_per_hour: 3.0,
                max_pod_age: Duration::from_secs(3 * HOUR as u64),
            },
            roomy(),
        );
        assert!(matches!(
            refusal(&rig.create(&tiny, "run-refused").unwrap_err()),
            SpendRefusal::OverBudget { .. }
        ));
        assert!(rig.db.budgets_of_plan("run-refused").unwrap().is_empty());

        // Invocation 1 binds `run-1` with 1.50 USD and creates two pods (0.66 each = 1.32 <= 1.50): still 1 row!
        let inv1 = rig.guard(
            SpendPolicy {
                budget_usd: 1.50,
                max_burn_usd_per_hour: 3.0,
                max_pod_age: Duration::from_secs(3 * HOUR as u64),
            },
            roomy(),
        );
        inv1.bind_plan("run-1").unwrap();
        create_for(&rig.db, &inv1, "run-1", "class-a").unwrap();
        create_for(&rig.db, &inv1, "run-1", "class-b").unwrap();
        let rows = rig.db.budgets_of_plan("run-1").unwrap();
        assert_eq!(rows.len(), 1, "one row per invocation: {rows:?}");
        assert!((rows[0].budget_usd - 1.50).abs() < 1e-9);
        assert!((rows[0].max_burn - 3.0).abs() < 1e-9);
        assert!(matches!(
            refusal(&create_for(&rig.db, &inv1, "run-1", "class-c").unwrap_err()),
            SpendRefusal::OverBudget { budget, .. } if (*budget - 1.50).abs() < 1e-9
        ));

        // Prove `check_budget` reads the persisted SQLite `budgets` row once recorded: lowering the stored row in
        // SQLite refuses a create that `policy.budget_usd` in memory would have admitted.
        rig.db.overwrite_budget_usd(rows[0].id, 1.35);
        let tight = create_for(&rig.db, &inv1, "run-1", "class-d").unwrap_err();
        assert!(
            matches!(refusal(&tight), SpendRefusal::OverBudget { budget, .. } if (*budget - 1.35).abs() < 1e-9),
            "{tight:#}"
        );

        // Invocation 2 (a later resume of `run-1` with `--budget-usd 3.00`) records a second `budgets` row.
        rig.at(60);
        let inv2 = rig.guard(
            SpendPolicy {
                budget_usd: 3.00,
                max_burn_usd_per_hour: 3.0,
                max_pod_age: Duration::from_secs(3 * HOUR as u64),
            },
            roomy(),
        );
        inv2.bind_plan("run-1").unwrap();
        create_for(&rig.db, &inv2, "run-1", "class-d").unwrap();
        let rows = rig.db.budgets_of_plan("run-1").unwrap();
        assert_eq!(rows.len(), 2, "second invocation adds one row: {rows:?}");
        assert!((rows[1].budget_usd - 3.00).abs() < 1e-9);
    }

    /// POOT-1683 (item 5): HTTP 429 pauses the whole `RunPod` client (including clones) for `Retry-After` seconds
    /// (falling back to bounded `DEFAULT_RETRY_AFTER` when absent or malformed), and 401 / 429 on reads as well as
    /// creates are handled cleanly (`401` latches `HaltKind::Key`; `429` on `balance` is not misclassified as
    /// `BalanceUnreadable`).
    #[test]
    fn a_429_pauses_the_whole_client_and_401_or_429_on_reads_are_handled() {
        use crate::runpod::mock::MockReply;

        // 1. 429 on create with `Retry-After: 7`, absent header (10 s default), and malformed header (10 s default).
        let rig = Rig::new();
        let rp = rig.rp();
        let peer_rp = rp.clone();
        let clock = rig.clock.clone();
        let guard = SpendGuard::new(rp, &rig.db, policy(), roomy(), move || clock.get());
        {
            let mut state = rig.mock.state.lock().unwrap();
            state
                .next_create_replies
                .push_back(MockReply::rate_limited(Some("7"), "slow down"));
            state
                .next_create_replies
                .push_back(MockReply::rate_limited(None, "no header"));
            state
                .next_create_replies
                .push_back(MockReply::rate_limited(Some("not-an-int"), "bad header"));
        }
        assert_eq!(rig.clock.secs(), 0);
        let e1 = rig.create(&guard, "run-1").unwrap_err();
        assert_eq!(
            e1.downcast_ref::<CreateError>().map(|e| e.status),
            Some(429)
        );
        assert_eq!(rig.clock.secs(), 7, "paused for Retry-After: 7");
        assert!(
            rig.db.spend_halt().unwrap().is_none(),
            "429 latches no halt"
        );
        assert_eq!(
            rig.db.spend_creates_of_plan("run-1").unwrap(),
            0,
            "429 refusal does not count against the breaker"
        );

        let e2 = rig.create(&guard, "run-1").unwrap_err();
        assert_eq!(
            e2.downcast_ref::<CreateError>().map(|e| e.status),
            Some(429)
        );
        assert_eq!(rig.clock.secs(), 17, "absent Retry-After pauses 10s");

        let e3 = rig.create(&guard, "run-1").unwrap_err();
        assert_eq!(
            e3.downcast_ref::<CreateError>().map(|e| e.status),
            Some(429)
        );
        assert_eq!(rig.clock.secs(), 27, "malformed Retry-After pauses 10s");

        // 2. Client-wide pause across clones + 429 on pre-create reads (`catalog`, `balance`, `limits`, `list_pods`).
        rig.mock
            .state
            .lock()
            .unwrap()
            .next_catalogs
            .push_back(MockReply::rate_limited(Some("4"), "catalog rate limit"));
        let cat_429 = rig.create(&guard, "run-1").unwrap_err();
        assert!(crate::runpod::is_rate_limited(&cat_429));
        assert_eq!(rig.clock.secs(), 31, "paused 4s on catalog 429");

        rig.mock
            .state
            .lock()
            .unwrap()
            .next_balances
            .push_back(MockReply::rate_limited(Some("12"), "balance rate limit"));
        let bal_429 = rig.create(&guard, "run-1").unwrap_err();
        assert!(
            crate::runpod::is_rate_limited(&bal_429),
            "429 on balance must remain rate-limited, not BalanceUnreadable: {bal_429:#}"
        );
        assert!(bal_429.downcast_ref::<SpendRefusal>().is_none());
        assert_eq!(rig.clock.secs(), 43, "paused 12s on balance 429");

        rig.mock
            .state
            .lock()
            .unwrap()
            .next_limits
            .push_back(MockReply::rate_limited(Some("5"), "limits rate limit"));
        let lim_429 = rig.create(&guard, "run-1").unwrap_err();
        assert!(crate::runpod::is_rate_limited(&lim_429));
        assert_eq!(rig.clock.secs(), 48, "paused 5s on account/limits 429");

        rig.mock
            .state
            .lock()
            .unwrap()
            .next_lists
            .push_back(MockReply::rate_limited(Some("6"), "list rate limit"));
        let list_429 = peer_rp.list_pods().unwrap_err();
        assert!(crate::runpod::is_rate_limited(&list_429));
        assert_eq!(rig.clock.secs(), 54, "cloned client shares RateLimiter");

        rig.mock
            .state
            .lock()
            .unwrap()
            .next_lists
            .push_back(MockReply::rate_limited(Some("9999"), "huge header"));
        let capped_429 = peer_rp.list_pods().unwrap_err();
        assert!(crate::runpod::is_rate_limited(&capped_429));
        assert_eq!(
            rig.clock.secs(),
            354,
            "extreme Retry-After is clamped at MAX_RETRY_AFTER (300s)"
        );

        // 3. 401 on EVERY read path (`catalog`, `balance`, `account/limits`, `list_pods`, `get_pod`) latches `Key`.
        for route in ["catalog", "balance", "limits", "tick_limits", "get_pod"] {
            let rig = Rig::new();
            let guard = rig.guard(policy(), roomy());
            {
                let mut state = rig.mock.state.lock().unwrap();
                match route {
                    "catalog" => state
                        .next_catalogs
                        .push_back(MockReply::problem(401, "revoked key")),
                    "balance" => state
                        .next_balances
                        .push_back(MockReply::problem(401, "revoked key")),
                    "limits" | "tick_limits" => state
                        .next_limits
                        .push_back(MockReply::problem(401, "revoked key")),
                    "get_pod" => state
                        .next_gets
                        .push_back(MockReply::problem(401, "revoked key")),
                    _ => unreachable!(),
                }
            }
            match route {
                "tick_limits" => {
                    guard.tick().unwrap();
                }
                "get_pod" => {
                    let err = guard.get_pod("pod-1").unwrap_err();
                    assert!(crate::runpod::is_unauthorized(&err), "{route}: {err:#}");
                }
                _ => {
                    let err = rig.create(&guard, "run-1").unwrap_err();
                    assert!(
                        matches!(
                            refusal(&err),
                            SpendRefusal::Halted(halts) if halts.iter().any(|h| h.kind == HaltKind::Key)
                        ),
                        "{route}: {err:#}"
                    );
                }
            }
            assert_eq!(
                rig.db.spend_halt().unwrap().map(|h| h.kind),
                Some(HaltKind::Key),
                "401 on {route} must latch HaltKind::Key"
            );
        }
    }

    /// POOT-1683 (item 7): a create whose hourly price would push `spendRate.current + price` past Runpod's
    /// `spendRate.limit` is refused with `OverAccountSpendLimit` before `POST /v2/pods` is sent.
    #[test]
    fn a_create_exceeding_account_spend_rate_limit_is_refused_before_post() {
        let rig = Rig::new();
        {
            let mut state = rig.mock.state.lock().unwrap();
            state.balance = Some(100.0);
            state.gpu_price = 0.50;
            state.spend_rate = 9.70;
            state.spend_rate_limit = 10.00;
        }
        let guard = rig.guard(
            SpendPolicy {
                budget_usd: 50.0,
                max_burn_usd_per_hour: 20.0,
                max_pod_age: Duration::from_secs(HOUR as u64),
            },
            roomy(),
        );
        let err = rig.create(&guard, "run-1").unwrap_err();
        assert!(
            matches!(
                refusal(&err),
                SpendRefusal::OverAccountSpendLimit {
                    limit,
                    current,
                    pod,
                } if (*limit - 10.0).abs() < 1e-9
                    && (*current - 9.70).abs() < 1e-9
                    && (*pod - 0.50).abs() < 1e-9
            ),
            "{err:#}"
        );
        assert_eq!(rig.mock.count(POST), 0);
    }

    /// POOT-1683 (item 8): `billingMode` is read from `GET /v2/billing/balance`: `PREPAID` enforces the balance
    /// reserve floor, `POSTPAID` skips the reserve floor (and prepaid settle delta) while still enforcing plan
    /// budgets and burn limits, and missing or unknown `billingMode` fails closed (`BalanceUnreadable`).
    #[test]
    fn billing_mode_applies_the_reserve_to_prepaid_skips_postpaid_and_fails_closed_when_unknown() {
        // 1. PREPAID with 0.0 USD balance refuses `BelowReserve`.
        let rig = Rig::new();
        rig.mock.state.lock().unwrap().balance = Some(0.0);
        let guard = rig.guard(policy(), roomy());
        assert!(matches!(
            refusal(&rig.create(&guard, "run-prepaid").unwrap_err()),
            SpendRefusal::BelowReserve { .. }
        ));
        assert_eq!(rig.mock.count(POST), 0);

        // 2. POSTPAID with 0.0 USD balance skips the reserve floor, admits the create, settles cleanly without a
        //    false `Mismatch` halt, and still enforces `OverBudget`!
        let rig = Rig::new();
        {
            let mut state = rig.mock.state.lock().unwrap();
            state.balance = Some(0.0);
            state.billing_mode = Some("POSTPAID".to_string());
        }
        let guard = rig.guard(
            SpendPolicy {
                budget_usd: 1.00,
                max_burn_usd_per_hour: 3.0,
                max_pod_age: Duration::from_secs(3 * HOUR as u64),
            },
            roomy(),
        );
        let pod = rig.create(&guard, "run-postpaid").unwrap();
        assert_eq!(pod.id, "pod-1");
        // Second 0.66 USD pod exceeds the 1.00 USD plan budget even on POSTPAID.
        assert!(matches!(
            refusal(&create_for(&rig.db, &guard, "run-postpaid", "other").unwrap_err()),
            SpendRefusal::OverBudget { .. }
        ));
        rig.at(HOUR);
        guard.delete_pod(&pod.id).unwrap();
        let (delta, ledger) = guard.settle(&rig).unwrap();
        assert_eq!(delta, 0.0);
        assert!((ledger - 0.22).abs() < 1e-9);
        assert!(rig.db.spend_halt().unwrap().is_none());

        // 3. Missing or unrecognized `billingMode` fails closed before sending `POST /v2/pods`.
        for bad_mode in [None, Some("ENTERPRISE".to_string())] {
            let rig = Rig::new();
            {
                let mut state = rig.mock.state.lock().unwrap();
                state.balance = Some(100.0);
                state.billing_mode = bad_mode.clone();
            }
            let guard = rig.guard(policy(), roomy());
            let err = rig.create(&guard, "run-bad-mode").unwrap_err();
            assert!(
                matches!(refusal(&err), SpendRefusal::BalanceUnreadable(_)),
                "{bad_mode:?}: {err:#}"
            );
            assert_eq!(rig.mock.count(POST), 0);
        }
    }

    /// POOT-1683 (item 9): `SpendLimits::STANDARD` and the `12 h` maximum pod age cap match ADR-0121 and the
    /// owner's Q3 answer (`2 * jobs + 2` per plan, `4` per hour, `10 min` gather window, `max(0.10 USD, 10%)`
    /// settle tolerance, `12 h` hard cap on pod age at create and extension).
    #[test]
    fn standard_limits_and_12h_pod_age_cap_match_adr_0121() {
        assert_eq!(SpendLimits::STANDARD.max_creates_per_plan, 4);
        assert_eq!(SpendLimits::for_jobs(1).max_creates_per_plan, 4);
        assert_eq!(SpendLimits::for_jobs(3).max_creates_per_plan, 8);
        assert_eq!(SpendLimits::STANDARD.max_creates_per_hour, 4);
        assert_eq!(
            SpendLimits::STANDARD.gather_window,
            Duration::from_secs(10 * 60)
        );
        assert!((SpendLimits::STANDARD.settle_tolerance - 0.10).abs() < 1e-12);
        assert!((SpendLimits::STANDARD.settle_floor_usd - 0.10).abs() < 1e-12);
        assert_eq!(
            SpendLimits::STANDARD.max_pod_age,
            Duration::from_secs(12 * 3600)
        );

        // 1. Per-hour breaker trips on the 5th create in an hour under `SpendLimits::STANDARD`.
        let rig = Rig::new();
        rig.mock.state.lock().unwrap().balance = Some(100.0);
        let guard = rig.guard(
            SpendPolicy {
                budget_usd: 100.0,
                max_burn_usd_per_hour: 10.0,
                max_pod_age: Duration::from_secs(HOUR as u64),
            },
            SpendLimits::for_jobs(10),
        );
        for i in 1..=4 {
            create_for(&rig.db, &guard, &format!("run-{i}"), &format!("c-{i}")).unwrap();
        }
        assert!(matches!(
            refusal(&create_for(&rig.db, &guard, "run-5", "c-5").unwrap_err()),
            SpendRefusal::Breaker(_)
        ));

        // 2. Per-plan breaker for `jobs = 2` (`2 * 2 + 2 = 6`) trips on create #7 across hours.
        let rig = Rig::new();
        rig.mock.state.lock().unwrap().balance = Some(100.0);
        let guard = rig.guard(
            SpendPolicy {
                budget_usd: 100.0,
                max_burn_usd_per_hour: 20.0,
                max_pod_age: Duration::from_secs(HOUR as u64),
            },
            SpendLimits::for_jobs(2),
        );
        for i in 1..=6 {
            rig.at(i * HOUR);
            create_for(&rig.db, &guard, "plan-two-jobs", &format!("c-{i}")).unwrap();
        }
        rig.at(7 * HOUR);
        assert!(matches!(
            refusal(&create_for(&rig.db, &guard, "plan-two-jobs", "c-7").unwrap_err()),
            SpendRefusal::Breaker(_)
        ));

        // 3. Gather window is 10 min (600 s): a burn halt keeps live pods at +599 s and deletes them at +600 s.
        let rig = Rig::new();
        let guard = rig.guard(policy(), SpendLimits::STANDARD);
        rig.create(&guard, "run-gather").unwrap();
        rig.mock.state.lock().unwrap().spend_rate = 9.0;
        guard.tick().unwrap();
        rig.at(599);
        guard.tick().unwrap();
        assert_eq!(rig.mock.count(DELETE_POD_1), 0);
        rig.at(600);
        guard.tick().unwrap();
        assert_eq!(rig.mock.count(DELETE_POD_1), 1);

        // 4. Settle tolerance is `max(0.10 USD, 10%)`: on a 1.00 USD ledger, a 1.20 USD drop (0.20 > 0.10) latches
        //    `Mismatch` (would have passed under the old 0.25 tolerance!).
        let rig = Rig::new();
        {
            let mut state = rig.mock.state.lock().unwrap();
            state.balance = Some(50.0);
            state.gpu_price = 1.00;
        }
        let guard = rig.guard(
            SpendPolicy {
                budget_usd: 10.0,
                max_burn_usd_per_hour: 5.0,
                max_pod_age: Duration::from_secs(HOUR as u64),
            },
            SpendLimits::STANDARD,
        );
        let pod = rig.create(&guard, "run-settle").unwrap();
        rig.at(HOUR);
        guard.delete_pod(&pod.id).unwrap();
        rig.mock.state.lock().unwrap().balance = Some(50.0 - 1.20);
        guard.settle(&rig).unwrap();
        assert_eq!(
            rig.db.spend_halt().unwrap().map(|h| h.kind),
            Some(HaltKind::Mismatch),
            "0.20 USD discrepancy on 1.00 USD ledger exceeds max(0.10 USD, 10%)"
        );

        // 5. Maximum pod age is capped at 12 h on create AND on claim extension (`created_at + 12 h`).
        let rig = Rig::new();
        rig.mock.state.lock().unwrap().balance = Some(100.0);
        let over_cap = rig.guard(
            SpendPolicy {
                budget_usd: 100.0,
                max_burn_usd_per_hour: 5.0,
                max_pod_age: Duration::from_secs(20 * HOUR as u64),
            },
            SpendLimits::STANDARD,
        );
        let created_at = rig.clock.get();
        let pod = rig.create(&over_cap, "run-cap").unwrap();
        let recorded = rig.db.spend_live_pod(&pod.id).unwrap().unwrap();
        assert_eq!(
            recorded.expires_at,
            created_at + 12 * HOUR,
            "20 h policy must be capped at 12 h from create"
        );
        // Extending claim 2 h later with another 20 h policy still caps `expires_at` at `created_at + 12 h`.
        rig.at(2 * HOUR);
        let owner = crate::db::ExecOwner::current().unwrap();
        rig.db
            .create_run_with_owner(
                &Run {
                    id: "run-claim-cap".into(),
                    kind: "exec".into(),
                    git_ref: String::new(),
                    scenario: "exec".into(),
                    models: Vec::new(),
                    gpu_types: CLASS.into(),
                    image: "img".into(),
                    status: "provisioning".into(),
                    pod_id: None,
                    repeats: 1,
                },
                Some(&owner),
            )
            .unwrap();
        rig.db
            .claim_pod(
                &PodClaim {
                    run_id: "run-claim-cap",
                    recorded: &owner,
                    owner: &owner,
                    pod_id: &pod.id,
                    endpoint: Some(("1.2.3.4", 40001)),
                },
                over_cap.claim_admission(),
            )
            .unwrap()
            .unwrap();
        assert_eq!(
            rig.db.spend_live_pod(&pod.id).unwrap().unwrap().expires_at,
            created_at + 12 * HOUR,
            "claim extension must never push expires_at past created_at + 12 h"
        );
        rig.at(12 * HOUR);
        over_cap.tick().unwrap();
        assert_eq!(rig.mock.count(DELETE_POD_1), 1);
    }

    /// POOT-1684 (item 3): when an intent closes `absent` after two missed resolving lists and a pod carrying
    /// its `<owner_prefix>i<id>` name appears on a later list, `SpendGuard::tick` records the late pod in the
    /// ledger (`status = 'reaping'`) and deletes it on that very tick without touching foreign pods.
    /// Mutation: skip `absent_intents` in `resolve_due_intents` or `resolve_intents`.
    #[test]
    fn a_pod_appearing_after_its_intent_closed_absent_is_recorded_and_deleted_by_tick() {
        let rig = Rig::new();
        {
            let mut state = rig.mock.state.lock().unwrap();
            state.balance = Some(50.0);
            state
                .next_creates
                .push_back((502, r#"{"title":"Bad Gateway","status":502}"#.into()));
        }
        let guard = rig.guard(policy(), SpendLimits::STANDARD);
        let err = rig.create(&guard, "run-absent").unwrap_err();
        assert!(err.downcast_ref::<CreateHold>().is_some(), "{err:#}");

        rig.at(RESOLVE_AFTER_SECS);
        guard.tick().unwrap();
        assert_eq!(rig.db.intent_outcome(1).unwrap(), IntentOutcome::Open);

        rig.at(RESOLVE_AFTER_SECS + MISS_SPACING_SECS);
        guard.tick().unwrap();
        assert_eq!(rig.db.intent_outcome(1).unwrap(), IntentOutcome::Absent);

        let late_name = rig.db.pod_owner_prefix().unwrap().intent_name(1);
        rig.mock.state.lock().unwrap().pods = pod_page(&[
            ("pod-late".into(), late_name),
            ("foreign-pod".into(), "other-users-pod".into()),
        ]);
        rig.at(RESOLVE_AFTER_SECS + MISS_SPACING_SECS + 60);
        guard.tick().unwrap();

        assert_eq!(rig.mock.count("DELETE /v2/pods/pod-late"), 1);
        assert_eq!(rig.mock.count("DELETE /v2/pods/foreign-pod"), 0);
        assert_eq!(
            rig.db.intent_outcome(1).unwrap(),
            IntentOutcome::Deleted {
                pod_id: "pod-late".to_string()
            }
        );
        assert!(rig.db.spend_unconfirmed_pods().unwrap().is_empty());
        assert_eq!(
            rig.db.pod_record("pod-late").unwrap().unwrap().status,
            "terminated"
        );
    }

    /// POOT-1684 (item 10 / POOT-1708 finding 3): `latch_teardown_halt` stores `halts.pod_id` and deduplicates
    /// by `pod_id` even when `reason` differs, and `SpendRefusal::Halted` on both `create_pod` and an extending
    /// `claim_pod` names every active halt so an older `drain` never hides stuck `teardown` pods.
    #[test]
    fn refused_create_and_claim_name_every_active_halt_and_teardown_deduplicates_by_pod_id() {
        let rig = Rig::new();
        rig.mock.state.lock().unwrap().balance = Some(100.0);
        let guard = rig.guard(policy(), SpendLimits::STANDARD);
        let pod = rig.create(&guard, "run-before-halts").unwrap();

        rig.db
            .latch_halt(HaltKind::Drain, "pause after current sweep", 10)
            .unwrap();
        rig.db
            .latch_teardown_halt("pod-stuck-a", "gateway 502 on delete", 20)
            .unwrap();
        rig.db
            .latch_teardown_halt("pod-stuck-a", "different error text on retry", 30)
            .unwrap();
        rig.db
            .latch_teardown_halt("pod-stuck-b", "connection reset", 40)
            .unwrap();

        let halts = rig.db.spend_halts().unwrap();
        assert_eq!(halts.len(), 3, "{halts:?}");
        assert_eq!(halts[0].pod_id, None);
        assert_eq!(halts[1].pod_id.as_deref(), Some("pod-stuck-a"));
        assert!(
            halts[1].reason.contains("gateway 502"),
            "{}",
            halts[1].reason
        );
        assert_eq!(halts[2].pod_id.as_deref(), Some("pod-stuck-b"));

        let create_err = create_for(&rig.db, &guard, "run-blocked", "other-class").unwrap_err();
        let create_msg = format!("{create_err:#}");
        for expected in [
            "drain: pause after current sweep",
            "teardown: pod pod-stuck-a could not be deleted: gateway 502 on delete",
            "teardown: pod pod-stuck-b could not be deleted: connection reset",
        ] {
            assert!(
                create_msg.contains(expected),
                "missing {expected:?} in: {create_msg}"
            );
        }

        // Extending claim 1 h later must also name all three active halts.
        rig.at(HOUR);
        let owner = crate::db::ExecOwner::current().unwrap();
        rig.db
            .create_run_with_owner(
                &Run {
                    id: "run-claim-blocked".into(),
                    kind: "exec".into(),
                    git_ref: String::new(),
                    scenario: "exec".into(),
                    models: Vec::new(),
                    gpu_types: CLASS.into(),
                    image: "img".into(),
                    status: "provisioning".into(),
                    pod_id: None,
                    repeats: 1,
                },
                Some(&owner),
            )
            .unwrap();
        let claim_refused = rig
            .db
            .claim_pod(
                &PodClaim {
                    run_id: "run-claim-blocked",
                    recorded: &owner,
                    owner: &owner,
                    pod_id: &pod.id,
                    endpoint: Some(("1.2.3.4", 40001)),
                },
                guard.claim_admission(),
            )
            .unwrap()
            .unwrap_err();
        let claim_msg = claim_refused.to_string();
        for expected in [
            "drain: pause after current sweep",
            "teardown: pod pod-stuck-a could not be deleted",
            "teardown: pod pod-stuck-b could not be deleted",
        ] {
            assert!(
                claim_msg.contains(expected),
                "missing {expected:?} in: {claim_msg}"
            );
        }
    }
}
